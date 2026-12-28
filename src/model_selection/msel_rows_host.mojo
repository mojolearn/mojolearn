# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ROW STEPS OF THE META-ESTIMATORS on the host column (model_selection/msel_entry_table.mojo layout V5): a class
code's place, the rows that hold a code, one self-training round, one column of an answer. The device column is
model_selection/msel_rows_device.mojo; the words a row is judged by (`self_order_key`, `self_row_taken`) are written
once, here, and compiled into both, so a row is picked by the same integer compares on every column.

Moved here from ensemble/ensemble_member.mojo and ensemble/meta_more_run.mojo `self_select`, whose loops ran on the host
on a GPU's path too. No state. Every pass is split over the host's cores.
"""
from std.builtin.sort import sort
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk

comptime _I32H = MutPointer[Int32, MutUntrackedOrigin]
comptime _U64H = MutPointer[UInt64, MutUntrackedOrigin]

comptime SELF_SIGN = UInt64(1) << 63
comptime SELF_INFINITY = UInt64(0x7FF) << 52
#: The key of a NaN: after every number's.
comptime SELF_KEY_LAST = ~UInt64(0)

comptime MSEL_ROWS_CODE_WORDS = "model-selection helpers: a class code is outside its table"
comptime MSEL_ROWS_DIMS_WORDS = "model-selection helpers: a row step's sizes and addresses do not fit"


@always_inline
def self_order_key(bits: UInt64) -> UInt64:
    """The float64 word `bits` as an integer that is the smaller the larger the number (both zeros alike, a NaN last)."""
    var size = bits & ~SELF_SIGN
    if size > SELF_INFINITY:
        return SELF_KEY_LAST
    if size == 0:
        return ~SELF_SIGN
    if (bits & SELF_SIGN) != 0:
        return bits
    return ~(bits | SELF_SIGN)


@always_inline
def self_row_taken(key: UInt64, r: Int, cut: UInt64, upto: Int) -> Bool:
    """Row `r` of key `key` is among those before the cut: a larger probability than its, or as large and an earlier row
    than `upto`."""
    return key < cut or (key == cut and r < upto)


def msel_rows_check(n: Int, a: Int, b: Int, c: Int) raises:
    """The sizes and addresses of a row step over `n` rows. Once per operation."""
    if n < 0 or (n > 0 and (a == 0 or b == 0 or c == 0)):
        raise Error(String(MSEL_ROWS_DIMS_WORDS))


def msel_place_host_run(table: Int, n_table: Int, codes: Int, n: Int, dst: Int) raises -> Int:
    """MH_PLACE_I32: dst[i] = table[codes[i] + 1], so a row of no class (code -1) takes the table's first word."""
    msel_rows_check(n, table, codes, dst)
    if n == 0:
        return 0
    var tasks = max(host_predict_task_count_work(n, 3 * n), 1)
    var chunk = host_predict_chunk(n, tasks)
    var bad = List[UInt8](length=tasks, fill=UInt8(0))
    var bad_at = Int(bad.unsafe_ptr())

    def _part(t: Int) {imm table, imm n_table, imm codes, imm n, imm dst, imm chunk, imm bad_at}:
        var words = _I32H(unsafe_from_address=table)
        var src = _I32H(unsafe_from_address=codes)
        var into = _I32H(unsafe_from_address=dst)
        for i in range(t * chunk, min((t + 1) * chunk, n)):
            var at = Int(src[i]) + 1
            if at < 0 or at >= n_table:
                MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=bad_at)[t] = UInt8(1)
            else:
                into[i] = words[at]

    host_parallelize(_part, tasks)
    for t in range(tasks):  # small-loop(the tasks' flags)
        if bad[t] != UInt8(0):
            raise Error(String(MSEL_ROWS_CODE_WORDS))
    return 0


def msel_rows_where_host_run(codes: Int, n: Int, want: Int, hit: Int, rest: Int) raises -> Int:
    """MH_ROWS_WHERE_I32: the int32 numbers of the rows whose code is `want`, ascending, into `hit`, the others into
    `rest` (either address 0: not written); how many there are of the first. Two passes: the tasks count, then each
    writes from its own place."""
    msel_rows_check(n, codes, codes, codes)
    if n == 0:
        return 0
    var tasks = max(host_predict_task_count_work(n, 2 * n), 1)
    var chunk = host_predict_chunk(n, tasks)
    var found = List[Int](length=tasks + 1, fill=0)
    var found_at = Int(found.unsafe_ptr())

    def _count(t: Int) {imm codes, imm n, imm want, imm chunk, imm found_at}:
        var src = _I32H(unsafe_from_address=codes)
        var c = 0
        for i in range(t * chunk, min((t + 1) * chunk, n)):
            c += 1 if Int(src[i]) == want else 0
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=found_at)[t + 1] = c

    host_parallelize(_count, tasks)
    for t in range(tasks):  # small-loop(the tasks: where each one's rows start)
        found[t + 1] += found[t]
    var total = found[tasks]
    if hit == 0 and rest == 0:
        return total

    def _write(t: Int) {imm codes, imm n, imm want, imm chunk, imm found_at, imm hit, imm rest}:
        var src = _I32H(unsafe_from_address=codes)
        var h = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=found_at)[t]
        for i in range(t * chunk, min((t + 1) * chunk, n)):
            if Int(src[i]) == want:
                if hit != 0:
                    _I32H(unsafe_from_address=hit)[h] = Int32(i)
                h += 1
            elif rest != 0:
                _I32H(unsafe_from_address=rest)[i - h] = Int32(i)

    host_parallelize(_write, tasks)
    _ = len(found)  # read through its address by the tasks
    return total


def msel_self_round_check(m: Int, k: Int, n: Int, proba: Int, rows: Int, place: Int, marks: Int, iters: Int) raises:
    """The sizes and addresses of MH_SELF_ROUND. Once per round."""
    msel_rows_check(m, proba, rows, place)
    msel_rows_check(n, marks, iters, marks)
    if k < 1 or m > n:
        raise Error(String(MSEL_ROWS_DIMS_WORDS))


def msel_self_round_host_run(proba: Int, rows: Int, place: Int, marks: Int, iters: Int, m: Int, k: Int, n: Int,
                             best_only: Bool, threshold: UInt64, k_best: Int, round: Int) raises -> Int:
    """MH_SELF_ROUND, one round of scikit-learn's SelfTrainingClassifier.fit (semi_supervised/_self_training.py): of the
    `m` unlabelled rows (their numbers at `rows`, their float64 probabilities m x k at `proba`) the ones whose largest
    probability is above `threshold`, or with `best_only` the `k_best` largest (every row when there are no more;
    scikit-learn's argpartition leaves ties to chance, here the earlier row wins), take the place of their first most
    probable class in `marks` and `round` in `iters` (n words each). Answers how many rows were taken."""
    msel_self_round_check(m, k, n, proba, rows, place, marks, iters)
    if m == 0:
        return 0
    var best = List[Int32](length=m, fill=Int32(0))
    var keys = List[UInt64](length=m, fill=SELF_KEY_LAST)
    var best_at = Int(best.unsafe_ptr())
    var keys_at = Int(keys.unsafe_ptr())
    var tasks = max(host_predict_task_count_work(m, m * k), 1)
    var chunk = host_predict_chunk(m, tasks)

    def _top(t: Int) {imm proba, imm m, imm k, imm chunk, imm best_at, imm keys_at}:
        var p = _U64H(unsafe_from_address=proba)
        for r in range(t * chunk, min((t + 1) * chunk, m)):
            var b = 0
            var key = self_order_key(p[r * k])
            for c in range(1, k):
                var other = self_order_key(p[r * k + c])
                if other < key:
                    key = other
                    b = c
            _I32H(unsafe_from_address=best_at)[r] = Int32(b)
            _U64H(unsafe_from_address=keys_at)[r] = key

    host_parallelize(_top, tasks)
    var cut = self_order_key(threshold)
    var upto = 0
    if best_only and k_best >= m:
        cut = SELF_KEY_LAST
        upto = m
    elif best_only:
        var order = List[Int](capacity=m)
        for r in range(m):  # native data loop (the host column's row numbers, sorted below)
            order.append(r)

        def larger_first(a: Int, b: Int) {imm keys_at} -> Bool:
            var key = _U64H(unsafe_from_address=keys_at)
            return key[a] < key[b] or (key[a] == key[b] and a < b)

        sort(Span(unsafe_ptr=order.unsafe_ptr(), length=m), larger_first)
        cut = keys[order[max(k_best, 1) - 1]]
        upto = order[max(k_best, 1) - 1] + 1
    var taken = List[Int](length=tasks, fill=0)
    var taken_at = Int(taken.unsafe_ptr())

    def _mark(t: Int) {imm rows, imm place, imm marks, imm iters, imm m, imm n, imm chunk, imm best_at, imm keys_at,
                       imm cut, imm upto, imm round, imm taken_at}:
        var count = 0
        for r in range(t * chunk, min((t + 1) * chunk, m)):
            if not self_row_taken(_U64H(unsafe_from_address=keys_at)[r], r, cut, upto):
                continue
            var row = Int(_I32H(unsafe_from_address=rows)[r])
            if row < 0 or row >= n:
                continue
            _I32H(unsafe_from_address=marks)[row] = _I32H(unsafe_from_address=place)[
                Int(_I32H(unsafe_from_address=best_at)[r])]
            _I32H(unsafe_from_address=iters)[row] = Int32(round)
            count += 1
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=taken_at)[t] = count

    host_parallelize(_mark, tasks)
    var total = 0
    for t in range(tasks):  # small-loop(the tasks' counts)
        total += taken[t]
    _ = len(best)  # read through their addresses by the tasks and the comparator
    _ = len(keys)
    return total


def msel_f64_column_check(n: Int, width: Int, col: Int, dst_width: Int, dst_col: Int, src: Int, dst: Int) raises:
    """The sizes and addresses of MH_F64_COLUMN. Once per operation."""
    msel_rows_check(n, src, dst, src)
    if width < 1 or col < 0 or col >= width or dst_width < 1 or dst_col < 0 or dst_col >= dst_width:
        raise Error(String(MSEL_ROWS_DIMS_WORDS))


def msel_f64_column_host_run(src: Int, dst: Int, bounds: Int, n: Int, width: Int, col: Int, dst_width: Int,
                             dst_col: Int, negated: Bool) raises -> Int:
    """MH_F64_COLUMN: column `col` of the float64 rows at `src` (n x width) into column `dst_col` of those at `dst`
    (n x dst_width), its sign turned when `negated`; `bounds` (0: not asked) gets its least and largest word (a NaN is
    neither). Words are moved, not computed."""
    msel_f64_column_check(n, width, col, dst_width, dst_col, src, dst)
    if n == 0:
        return 0
    var tasks = max(host_predict_task_count_work(n, 2 * n), 1)
    var chunk = host_predict_chunk(n, tasks)
    var flip = SELF_SIGN if negated else UInt64(0)
    var least = List[UInt64](length=tasks, fill=UInt64(0))
    var most = List[UInt64](length=tasks, fill=SELF_KEY_LAST)
    var least_at = Int(least.unsafe_ptr())
    var most_at = Int(most.unsafe_ptr())

    def _part(t: Int) {imm src, imm dst, imm n, imm width, imm col, imm dst_width, imm dst_col, imm chunk, imm flip,
                       imm least_at, imm most_at}:
        var a = _U64H(unsafe_from_address=src)
        var b = _U64H(unsafe_from_address=dst)
        var low = UInt64(0)
        var high = SELF_KEY_LAST
        for i in range(t * chunk, min((t + 1) * chunk, n)):
            var word = a[i * width + col] ^ flip
            b[i * dst_width + dst_col] = word
            var key = self_order_key(word)
            if key != SELF_KEY_LAST:
                low = max(low, key)
                high = min(high, key)
        _U64H(unsafe_from_address=least_at)[t] = low
        _U64H(unsafe_from_address=most_at)[t] = high

    host_parallelize(_part, tasks)
    if bounds != 0:
        var low = UInt64(0)
        var high = SELF_KEY_LAST
        for t in range(tasks):  # small-loop(the tasks' bounds)
            low = max(low, least[t])
            high = min(high, most[t])
        var into = _U64H(unsafe_from_address=bounds)
        into[0] = self_key_word(low)
        into[1] = self_key_word(high)
    return 0


@always_inline
def self_key_word(key: UInt64) -> UInt64:
    """The float64 word whose `self_order_key` is `key` (a zero for either zero's)."""
    if key == ~SELF_SIGN:
        return UInt64(0)
    if (key & SELF_SIGN) != 0:
        return key
    return ~key & ~SELF_SIGN
