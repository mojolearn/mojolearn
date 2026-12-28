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


def msel_place_check(n: Int, table: Int, codes: Int, dst: Int, n_table: Int, tables: Int, width: Int) raises:
    """The sizes and addresses of MH_PLACE_I32. Once per operation."""
    msel_rows_check(n, table, codes, dst)
    if n_table < 1 or tables < 1 or width < 1:
        raise Error(String(MSEL_ROWS_DIMS_WORDS))


def msel_place_host_run(table: Int, n_table: Int, codes: Int, n: Int, tables: Int, width: Int, dst: Int) raises -> Int:
    """MH_PLACE_I32: the n x `width` codes placed by each of the `tables` tables, one block after another at `dst`: the code
    of row i's column o takes word code + 1 of table (j, o), `n_table` words at `table` + (j * width + o) * n_table, so
    one of no class (-1) takes that table's first word."""
    msel_place_check(n, table, codes, dst, n_table, tables, width)
    if n == 0:
        return 0
    var cells = n * width
    var total = cells * tables
    var tasks = max(host_predict_task_count_work(total, 3 * total), 1)
    var chunk = host_predict_chunk(total, tasks)
    var bad = List[UInt8](length=tasks, fill=UInt8(0))
    var bad_at = Int(bad.unsafe_ptr())

    def _part(t: Int) {imm table, imm n_table, imm codes, imm cells, imm width, imm total, imm dst, imm chunk, imm bad_at}:
        var src = _I32H(unsafe_from_address=codes)
        var into = _I32H(unsafe_from_address=dst)
        var begin = t * chunk
        var end = min((t + 1) * chunk, total)
        while begin < end:  # small-loop(the tables this task writes for)
            var j = begin // cells
            var stop = min((j + 1) * cells, end)
            var words = _I32H(unsafe_from_address=table) + j * width * n_table
            var o = (begin - j * cells) % width
            for e in range(begin, stop):
                var at = Int(src[e - j * cells]) + 1
                if at < 0 or at >= n_table:
                    MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=bad_at)[t] = UInt8(1)
                else:
                    into[e] = words[o * n_table + at]
                o = o + 1 if o + 1 < width else 0
            begin = stop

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


def msel_f64_column_check(n: Int, width: Int, col: Int, src: Int, dst: Int) raises:
    """The sizes and addresses of MH_F64_COLUMN. Once per operation."""
    msel_rows_check(n, src, dst, src)
    if width < 1 or col < 0 or col >= width:
        raise Error(String(MSEL_ROWS_DIMS_WORDS))


def msel_f64_column_host_run(src: Int, dst: Int, bounds: Int, n: Int, width: Int, col: Int, negated: Bool) raises -> Int:
    """MH_F64_COLUMN: column `col` of the float64 rows at `src` (n x width) into the n words at `dst`, its sign turned when
    `negated`; `bounds` (0: not asked) gets its least and largest word (a NaN is neither). Words are moved, not
    computed. (A column that is only moved or widened is core/member_convert.mojo's.)"""
    msel_f64_column_check(n, width, col, src, dst)
    if n == 0:
        return 0
    var tasks = max(host_predict_task_count_work(n, 2 * n), 1)
    var chunk = host_predict_chunk(n, tasks)
    var flip = SELF_SIGN if negated else UInt64(0)
    var least = List[UInt64](length=tasks, fill=UInt64(0))
    var most = List[UInt64](length=tasks, fill=SELF_KEY_LAST)
    var least_at = Int(least.unsafe_ptr())
    var most_at = Int(most.unsafe_ptr())

    def _part(t: Int) {imm src, imm dst, imm n, imm width, imm col, imm chunk, imm flip, imm least_at, imm most_at}:
        var a = _U64H(unsafe_from_address=src)
        var b = _U64H(unsafe_from_address=dst)
        var low = UInt64(0)
        var high = SELF_KEY_LAST
        for i in range(t * chunk, min((t + 1) * chunk, n)):
            var word = a[i * width + col] ^ flip
            b[i] = word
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


# ------------------------------------------------------------ MH_PLACE_W64


def msel_place_w64_host_run(table: Int, n_table: Int, codes: Int, n: Int, dst: Int) raises -> Int:
    """MH_PLACE_W64: MH_PLACE_I32 over a table of 64-bit words (a class's label, or a float64)."""
    msel_rows_check(n, table, codes, dst)
    if n == 0:
        return 0
    var tasks = max(host_predict_task_count_work(n, 3 * n), 1)
    var chunk = host_predict_chunk(n, tasks)
    var bad = List[UInt8](length=tasks, fill=UInt8(0))
    var bad_at = Int(bad.unsafe_ptr())

    def _part(t: Int) {imm table, imm n_table, imm codes, imm n, imm dst, imm chunk, imm bad_at}:
        var words = _U64H(unsafe_from_address=table)
        var src = _I32H(unsafe_from_address=codes)
        var into = _U64H(unsafe_from_address=dst)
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


# ------------------------------------------------------------ MH_PAIR_ROWS


@always_inline
def msel_pair_index(i: Int, j: Int, k: Int) -> Int:
    """The place of the class pair (i, j), i < j, among the pairs of k classes in order."""
    return i * (2 * k - i - 1) // 2 + (j - i - 1)


def msel_pair_starts(first: List[Int], k: Int, starts: Int):
    """`starts[p]`: where pair p's rows begin in the one list of every pair's (int64, one more than the pairs: the list's
    length), from where each class's rows begin (`first`, k + 1 words). A few words, once per operation."""
    var into = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=starts)
    var at = 0
    var p = 0
    for i in range(k):  # small-loop(the pairs' first class)
        for j in range(i + 1, k):  # small-loop(the pairs' second class)
            into[p] = Int64(at)
            at += first[i + 1] - first[i] + first[j + 1] - first[j]
            p += 1
    into[p] = Int64(at)


def msel_pair_rows_check(codes: Int, rows: Int, starts: Int, n: Int, k: Int) raises:
    """The sizes and addresses of MH_PAIR_ROWS. Once per operation."""
    msel_rows_check(n, codes, rows, starts)
    if k < 2 or starts == 0:
        raise Error(String(MSEL_ROWS_DIMS_WORDS))


def msel_pair_rows_host_run(codes: Int, rows: Int, starts: Int, upper: Int, n: Int, k: Int) raises -> Int:
    """MH_PAIR_ROWS: for each pair (i, j) of the `k` classes, i < j in order, the int32 numbers of the rows of either,
    ascending, one pair after another at `rows` ((k - 1) * n words; pair p's from `starts[p]`), and at `upper` (0: not
    asked) 1 where the row is of class j. The classes' rows are listed first, in two passes over the codes however many
    classes there are (the tasks count each class, then write from their own places), then each pair's two lists merged,
    one task a pair."""
    msel_pair_rows_check(codes, rows, starts, n, k)
    var held = List[Int32](length=max(n, 1), fill=Int32(0))
    var first = List[Int](length=k + 1, fill=0)
    if n == 0:
        msel_pair_starts(first, k, starts)
        return 0
    var tasks = max(host_predict_task_count_work(n, 3 * n), 1)
    var chunk = host_predict_chunk(n, tasks)
    var places = List[Int](length=tasks * (k + 1), fill=0)  # task t's rows of class c, then where they go; k: of none
    var places_at = Int(places.unsafe_ptr())
    var list_at = Int(held.unsafe_ptr())

    def _count(t: Int) {imm codes, imm n, imm k, imm chunk, imm places_at}:
        var src = _I32H(unsafe_from_address=codes)
        var own = List[Int](length=k + 1, fill=0)
        for i in range(t * chunk, min((t + 1) * chunk, n)):
            var c = Int(src[i])
            own[c if c >= 0 and c < k else k] += 1
        for c in range(k + 1):  # small-loop(the classes)
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=places_at)[t * (k + 1) + c] = own[c]

    host_parallelize(_count, tasks)
    var at = 0
    for c in range(k + 1):  # small-loop(the classes: where each task's rows of one start)
        if c == k and at != n:
            raise Error(String(MSEL_ROWS_CODE_WORDS))
        first[c] = at
        for t in range(tasks):  # small-loop(the tasks)
            var found = places[t * (k + 1) + c]
            places[t * (k + 1) + c] = at
            at += found

    def _list(t: Int) {imm codes, imm n, imm k, imm chunk, imm places_at, imm list_at}:
        var src = _I32H(unsafe_from_address=codes)
        var into = _I32H(unsafe_from_address=list_at)
        var own = List[Int](length=k, fill=0)
        for c in range(k):  # small-loop(the classes)
            own[c] = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=places_at)[t * (k + 1) + c]
        for i in range(t * chunk, min((t + 1) * chunk, n)):
            var c = Int(src[i])
            into[own[c]] = Int32(i)
            own[c] += 1

    host_parallelize(_list, tasks)
    _ = len(places)  # read through its address by the tasks
    msel_pair_starts(first, k, starts)
    var lower = List[Int](capacity=k * (k - 1) // 2)
    var higher = List[Int](capacity=k * (k - 1) // 2)
    for i in range(k):  # small-loop(the pairs' first class)
        for j in range(i + 1, k):  # small-loop(the pairs' second class)
            lower.append(i)
            higher.append(j)
    var held_at = Int(held.unsafe_ptr())
    var first_at = Int(first.unsafe_ptr())
    var lower_at = Int(lower.unsafe_ptr())
    var higher_at = Int(higher.unsafe_ptr())

    def _pair(p: Int) {imm held_at, imm first_at, imm lower_at, imm higher_at, imm rows, imm starts, imm upper}:
        var from_class = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=first_at)
        var i = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=lower_at)[p]
        var j = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=higher_at)[p]
        var listed = _I32H(unsafe_from_address=held_at)
        var a = from_class[i]
        var b = from_class[j]
        var to = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=starts)[p])
        while a < from_class[i + 1] or b < from_class[j + 1]:
            var second = a >= from_class[i + 1] or (b < from_class[j + 1] and listed[b] < listed[a])
            _I32H(unsafe_from_address=rows)[to] = listed[b] if second else listed[a]
            if upper != 0:
                _I32H(unsafe_from_address=upper)[to] = Int32(1) if second else Int32(0)
            if second:
                b += 1
            else:
                a += 1
            to += 1

    host_parallelize(_pair, len(lower), 4 * (k - 1) * n)
    _ = len(held)  # read through their addresses by the tasks
    _ = len(first)
    _ = len(lower)
    _ = len(higher)
    return 0


# ------------------------------------------------------------ MH_ROWS_EQUAL


@always_inline
def msel_words_equal(a: Int32, b: Int32, numbers: Bool) -> Bool:
    """Two 4-byte words alike; as float32 `numbers` both zeros are one number and a NaN is none."""
    if not numbers:
        return a == b
    var size = a & Int32(0x7FFFFFFF)
    if size > Int32(0x7F800000):
        return False
    return a == b or (size == Int32(0) and (b & Int32(0x7FFFFFFF)) == Int32(0))


def msel_rows_equal_check(a: Int, b: Int, index: Int, n: Int, t: Int, n_b: Int) raises:
    """The sizes and addresses of MH_ROWS_EQUAL. Once per operation."""
    msel_rows_check(n, a, b, a)
    if t < 1 or (index == 0 and n_b < n):
        raise Error(String(MSEL_ROWS_DIMS_WORDS))


def msel_rows_equal_host_run(a: Int, b: Int, index: Int, dst: Int, n: Int, t: Int, n_b: Int, numbers: Bool) raises -> Int:
    """MH_ROWS_EQUAL: how many of the `n` rows of `t` 4-byte words at `a` are the row of the same number at `b` (of
    `n_b` rows; row index[i] when `index` is given), and at `dst` (0: not asked) an int32 1 for each that is, 0 for the
    others. float32 words when `numbers`, else integers."""
    msel_rows_equal_check(a, b, index, n, t, n_b)
    if n == 0:
        return 0
    var tasks = max(host_predict_task_count_work(n, 2 * n * t), 1)
    var chunk = host_predict_chunk(n, tasks)
    var found = List[Int](length=tasks, fill=0)
    var found_at = Int(found.unsafe_ptr())

    def _part(u: Int) {imm a, imm b, imm index, imm dst, imm n, imm t, imm n_b, imm numbers, imm chunk, imm found_at}:
        var count = 0
        for i in range(u * chunk, min((u + 1) * chunk, n)):
            var row = Int(_I32H(unsafe_from_address=index)[i]) if index != 0 else i
            if row < 0 or row >= n_b:
                MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=found_at)[u] = -1
                return
            var alike = True
            for o in range(t):
                if not msel_words_equal(_I32H(unsafe_from_address=a)[i * t + o], _I32H(unsafe_from_address=b)[row * t + o],
                                        numbers):
                    alike = False
                    break
            if dst != 0:
                _I32H(unsafe_from_address=dst)[i] = Int32(1) if alike else Int32(0)
            count += 1 if alike else 0
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=found_at)[u] = count

    host_parallelize(_part, tasks)
    var total = 0
    for u in range(tasks):  # small-loop(the tasks' counts)
        if found[u] < 0:
            raise Error(String(MSEL_ROWS_DIMS_WORDS))
        total += found[u]
    return total


# ------------------------------------------------------------ MH_CLASS_COUNTS_I32


def msel_class_counts_check(codes: Int, lists: Int, counts: Int, n: Int, width: Int, k: Int, count: Int) raises -> List[Int]:
    """The sizes and addresses of MH_CLASS_COUNTS_I32; answers where each list's rows start among all of them, one word more
    than the lists. Once per operation."""
    msel_rows_check(n, codes, codes, codes)
    if k < 1 or width < 1 or count < 1 or lists == 0 or counts == 0:
        raise Error(String(MSEL_ROWS_DIMS_WORDS))
    var starts: List[Int] = [0]
    for s in range(count):  # small-loop(the lists)
        var at = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=lists)[2 * s]
        var rows = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=lists)[2 * s + 1]
        if rows < 0 or (at == 0 and rows > n):
            raise Error(String(MSEL_ROWS_DIMS_WORDS))
        starts.append(starts[s] + rows)
    return starts^


def msel_class_counts_host_run(codes: Int, lists: Int, counts: Int, n: Int, width: Int, k: Int, count: Int) raises -> Int:
    """MH_CLASS_COUNTS_I32: for each of the `count` lists of row numbers (the pair at `lists` + 2 s: the address of its int32
    numbers, 0 for the rows 0, 1, .., and how many) and each column of the n x `width` codes, k + 1 int32 words at
    `counts`: how many of the list's rows have no class there, then how many have each of the `k` codes."""
    var starts = msel_class_counts_check(codes, lists, counts, n, width, k, count)
    var cells = width * (k + 1)
    var size = count * cells + 1  # (the last word: the row numbers outside the codes)
    var total = starts[count]
    var tasks = max(host_predict_task_count_work(total, 3 * total * width), 1)
    var chunk = host_predict_chunk(total, tasks)
    var found = List[Int](length=tasks * size, fill=0)
    var found_at = Int(found.unsafe_ptr())
    var starts_at = Int(starts.unsafe_ptr())

    def _part(t: Int) {imm codes, imm lists, imm starts_at, imm n, imm width, imm k, imm cells, imm size, imm total,
                       imm chunk, imm found_at}:
        var src = _I32H(unsafe_from_address=codes)
        var first = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=starts_at)
        var own = List[Int](length=size, fill=0)
        var begin = t * chunk
        var end = min((t + 1) * chunk, total)
        var s = 0
        while begin < end:  # small-loop(the lists this task reads)
            while first[s + 1] <= begin:  # small-loop(the lists before them)
                s += 1
            var stop = min(first[s + 1], end)
            var index = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=lists)[2 * s]
            for i in range(begin - first[s], stop - first[s]):
                var row = Int(_I32H(unsafe_from_address=index)[i]) if index != 0 else i
                if row < 0 or row >= n:
                    own[size - 1] += 1
                    continue
                for o in range(width):
                    var c = Int(src[row * width + o])
                    own[s * cells + o * (k + 1) + (c + 1 if c >= 0 and c < k else 0)] += 1
            begin = stop
        for c in range(size):  # small-loop(the lists' classes)
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=found_at)[t * size + c] = own[c]

    host_parallelize(_part, tasks)
    var sums = List[Int](length=size, fill=0)
    for t in range(tasks):  # small-loop(the tasks' counts)
        for c in range(size):  # small-loop(the lists' classes)
            sums[c] += found[t * size + c]
    _ = len(starts)  # read through its address by the tasks
    if sums[size - 1] != 0:
        raise Error(String(MSEL_ROWS_DIMS_WORDS))
    for c in range(size - 1):  # small-loop(the lists' classes)
        _I32H(unsafe_from_address=counts)[c] = Int32(sums[c])
    return 0
