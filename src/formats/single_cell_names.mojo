# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE NAME AND LAYOUT WORK OF THE FRAMEWORK FRONT-ENDS (lane extras-into-core, 2026-12-09; Andrew: "The [torch] and
[anndata] extras: these need to be put into core"). Three pure functions the AnnData / MuData front-ends computed in
Python, now one core body every language reaches through the generic C function call
(core/schema/functions/single_cell.json; entry formats/single_cell_entry.mojo):

  name_positions(index, names | mask)   the positions of names in an index (pandas' Index.get_indexer of a unique
                                        index: the old `_reference_code`, `_groups_codes` and the genes of
                                        `_autocorr_inputs`), or the positions of a 0 / 1 mask's set entries (the
                                        genes of var['highly_variable']), or every position; a name not in the index
                                        is refused, the words naming the first one ({first}) and the first five
                                        ({unknown}, Python's list repr)
  intersect_names(names, counts)        the names common to every list (muon's pp.intersect_obs: the first list's
                                        names intersected with each next one's, pandas Index.intersection), as a
                                        keep flag per name of every list, each list's start, and whether a list's
                                        length differs from the common count (the old `intersect_obs` subsets those)
  long_frame(values, bins)              a (k, b) table as Squidpy's long frame (the old `_ripley_frames`: np.tile of
                                        the bins, np.repeat of the row index, the values flattened in C order)

TEXTS are the generic call's form: the items' UTF-8 bytes joined by chr(31) (core/schema/functions/h5ad.json THE C
FORM), borrowed for the call; a key refers to the caller's bytes (no copy). Names compare as UTF-8 bytes.

PARALLEL: every pass over names or table cells is split across the host's workers (core/host_parallel.mojo
`host_parallelize`, the task count from core/host_predict_threads.mojo): the separator count and the item starts
(count per task, then each task writes its own), the hash index (core/labels_score_keys.mojo ScoreKeyIndex, built in
parallel), every lookup, the mask compaction (count per task, then each task writes its own), the keep flags and the
long frame's cells. The per-list steps of intersect_names are a driver loop over the lists (a few modalities), each
step parallel inside.

CARE: once per public call; nothing here runs per row of a fit. No state."""
from core.fn_entry_kit import fn_text
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.labels_score_keys import ScoreLabelKey, ScoreKeyIndex, SCORE_UTF8
from core.py_str_repr import py_str_repr

comptime _KeyP = MutPointer[ScoreLabelKey, MutUntrackedOrigin]
comptime _IntP = MutPointer[Int, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]

#: the separator of a TEXTS value's items (the generic call's form)
comptime NAMES_SEPARATOR = 31
#: the default refusal of a name not in the index ({first}: the first such name's repr; {unknown}: the first five)
comptime NAMES_MISSING_TEXT = "ValueError: names not in the index: {unknown}"
#: the element dtype codes an array is read in (core/member_abi.mojo: F32 0, F64 1)
comptime NAMES_F32 = 0
comptime NAMES_F64 = 1


def names_tasks(count: Int, work: Int) -> Int:
    """The task count of a pass over `count` items of `work` in all, at least one (the one body of the single-cell
    modules' passes: this module's and formats/single_cell_exec.mojo's; lane w657a, was a copy there)."""
    return max(host_predict_task_count_work(max(1, count), max(1, work)), 1)


def names_text_list(address: Int, length: Int, var count: Int) raises -> List[String]:
    """A lent TEXTS value as its items (count items joined by chr(31)); an empty list lends no bytes and no items. ONE
    item given as a plain str (a TEXT value: its bytes and no item count) is the list of that one item. The one body of
    formats/h5ad_entry.mojo's keys and formats/single_cell_exec.mojo's modalities (lane w657a: each had its copy)."""
    var items = List[String]()
    if count == 0:
        if length == 0:
            return items^
        count = 1
    var text = fn_text(address, length)
    var bytes = text.as_bytes()
    var start = 0
    for k in range(len(bytes)):  # small-loop(the items' bytes: a few names)
        if Int(bytes[k]) == NAMES_SEPARATOR:
            items.append(String(text[byte=start:k]))
            start = k + 1
    items.append(String(text[byte=start:len(bytes)]))
    if len(items) != count:
        raise Error("RuntimeError: mojolearn core: a TEXT list lent " + String(len(items)) + " items, its count says "
            + String(count))
    return items^


def names_keys(address: Int, length: Int, var count: Int) raises -> List[ScoreLabelKey]:
    """The `count` items of a TEXTS value (`length` bytes at `address`, items joined by chr(31)) as UTF-8 keys over the
    caller's bytes. Two parallel passes: each task counts the separators of its byte range, then (after a prefix over
    the tasks) writes the start of every item its range begins. Refused when the separators do not make `count`
    items. ONE NAME given as a plain str (a TEXT value: its bytes and no item count, `names="g3"`) is the list of that
    one name, as scikit-learn / AnnData read a single key; an empty list lends no bytes and no items."""
    var keys = List[ScoreLabelKey]()
    if count == 0:
        if length == 0:
            return keys^
        count = 1  # one name (a str): was refused "a TEXTS value lent 2 bytes and no items"
    var src = _U8P(unsafe_from_address=address)
    var units = names_tasks(length, length)
    var chunk = host_predict_chunk(max(1, length), units)
    var counts = List[Int](length=units, fill=0)
    var cp = _IntP(unsafe_from_address=Int(counts.unsafe_ptr()))

    def tally(unit: Int) {imm chunk, imm length, imm src, imm cp}:
        var total = 0
        for i in range(unit * chunk, min((unit + 1) * chunk, length)):
            if Int(src[i]) == NAMES_SEPARATOR:
                total += 1
        cp[unit] = total

    host_parallelize(tally, units)
    var seen = 0
    for unit in range(units):  # small-loop(the task summaries, not the names)
        var amount = counts[unit]
        counts[unit] = seen
        seen += amount
    if seen + 1 != count:
        raise Error("RuntimeError: mojolearn core: a TEXTS value lent " + String(seen + 1) + " items, its count says "
            + String(count))
    # starts[k]: the first byte of item k; starts[count]: one past the last byte plus one (so item k ends at
    # starts[k + 1] - 1)
    var starts = List[Int](length=count + 1, fill=0)
    var sp = _IntP(unsafe_from_address=Int(starts.unsafe_ptr()))
    sp[count] = length + 1

    def mark(unit: Int) {imm chunk, imm length, imm src, imm cp, imm sp}:
        var item = cp[unit]
        for i in range(unit * chunk, min((unit + 1) * chunk, length)):
            if Int(src[i]) == NAMES_SEPARATOR:
                item += 1
                sp[item] = i + 1

    host_parallelize(mark, units)
    keys = List[ScoreLabelKey](unsafe_uninit_length=count)
    var kp = _KeyP(unsafe_from_address=Int(keys.unsafe_ptr()))
    var key_units = names_tasks(count, count)
    var key_chunk = host_predict_chunk(count, key_units)

    def fill(unit: Int) {imm key_chunk, imm count, imm sp, imm kp, imm address}:
        for k in range(unit * key_chunk, min((unit + 1) * key_chunk, count)):
            (kp + k).unsafe_write(ScoreLabelKey(SCORE_UTF8, 0, address + sp[k], sp[k + 1] - 1 - sp[k], False))

    host_parallelize(fill, key_units)
    _ = counts^
    _ = starts^
    return keys^


def _rows_in(index: ScoreKeyIndex, source: Int, count: Int, destination: Int):
    """Each of `count` keys at `source` looked up in `index`: its first row there, or -1 (int32 at `destination`). The
    parallel lookup of core/labels_score_keys.mojo `score_key_codes` (sorted_code False: the row itself), over a key
    range of a longer list."""
    var keys = _KeyP(unsafe_from_address=source)
    var dst = _I32P(unsafe_from_address=destination)
    # An immutable index is shared only across the synchronous worker join.
    var lookup = Pointer(to=index)
    var units = names_tasks(count, count * 8)
    var chunk = host_predict_chunk(max(1, count), units)

    def task(unit: Int) {imm chunk, imm count, imm dst, imm lookup, imm keys}:
        for i in range(unit * chunk, min((unit + 1) * chunk, count)):
            dst[i] = Int32(lookup[].lookup(keys[i], False))

    host_parallelize(task, units)
    _ = index


def _key_text(key: ScoreLabelKey) -> String:
    """A key's UTF-8 bytes as a String (the refusal's words only)."""
    var bytes = List[UInt8](capacity=key.count)
    var src = _U8P(unsafe_from_address=key.address)
    for i in range(key.count):  # small-loop(one name's bytes, in a refusal)
        bytes.append(src[i])
    return String(StringSlice(unsafe_from_utf8=Span(bytes)))


def _refuse_unknown(names: List[ScoreLabelKey], rows: List[Int32], text: String) raises:
    """Refuse the first names not found (rows -1): {first} the first one's repr, {unknown} the first five's list repr,
    in the order given (the old `_autocorr_inputs` words: `unknown[:5]`). Reached only on the refusal path."""
    var first = String("")
    var listed = String("[")
    var found = 0
    for i in range(len(rows)):  # small-loop(the refusal path: stops at the fifth unknown name)
        if Int(rows[i]) < 0:
            var shown = py_str_repr(_key_text(names[i]))
            if found == 0:
                first = shown
            else:
                listed += ", "
            listed += shown
            found += 1
            if found == 5:
                break
    listed += "]"
    raise Error(text.replace("{first}", first).replace("{unknown}", listed))


def _any_negative(rows: List[Int32]) -> Bool:
    """Whether any row is -1: one flag per task (parallel), then the few flags read."""
    var count = len(rows)
    if count == 0:
        return False
    var units = names_tasks(count, count)
    var chunk = host_predict_chunk(count, units)
    var flags = List[Int](length=units, fill=0)
    var fp = _IntP(unsafe_from_address=Int(flags.unsafe_ptr()))
    var rp = _I32P(unsafe_from_address=Int(rows.unsafe_ptr()))

    def task(unit: Int) {imm chunk, imm count, imm fp, imm rp}:
        for i in range(unit * chunk, min((unit + 1) * chunk, count)):
            if Int(rp[i]) < 0:
                fp[unit] = 1
                return

    host_parallelize(task, units)
    _ = rows
    for unit in range(units):  # small-loop(the task flags)
        if flags[unit] != 0:
            return True
    return False


def name_positions(index: List[ScoreLabelKey], names: List[ScoreLabelKey], names_given: Bool, mask: Int,
                   mask_count: Int, mask_given: Bool, text: String) raises -> List[Int64]:
    """The positions (module note): of each name in `index` (names given), else of the set entries of the 0 / 1 `mask`
    (one byte at `mask` per index entry: uint8, or a bool's same bytes), else every position. A name not in the index
    is refused in `text`."""
    var n = len(index)
    if names_given:
        var count = len(names)
        var rows = List[Int32](length=count, fill=Int32(-1))
        if count > 0 and n > 0:
            var hay = ScoreKeyIndex(Int(index.unsafe_ptr()), n, False, False)
            _rows_in(hay, Int(names.unsafe_ptr()), count, Int(rows.unsafe_ptr()))
            _ = hay^
        if _any_negative(rows):
            _refuse_unknown(names, rows, text)
        var out = List[Int64](unsafe_uninit_length=count)
        var op = _I64P(unsafe_from_address=Int(out.unsafe_ptr()))
        var rp = _I32P(unsafe_from_address=Int(rows.unsafe_ptr()))
        var units = names_tasks(count, count)
        var chunk = host_predict_chunk(max(1, count), units)

        def widen(unit: Int) {imm chunk, imm count, imm op, imm rp}:
            for i in range(unit * chunk, min((unit + 1) * chunk, count)):
                op[i] = Int64(rp[i])

        host_parallelize(widen, units)
        _ = rows^
        _ = index
        _ = names
        return out^
    if mask_given:
        if mask_count != n:
            raise Error("ValueError: name_positions: the mask has " + String(mask_count) + " entries, the index "
                + String(n))
        var src = _U8P(unsafe_from_address=mask)
        var units = names_tasks(n, n)
        var chunk = host_predict_chunk(max(1, n), units)
        var counts = List[Int](length=units, fill=0)
        var cp = _IntP(unsafe_from_address=Int(counts.unsafe_ptr()))

        def tally(unit: Int) {imm chunk, imm n, imm src, imm cp}:
            var total = 0
            for i in range(unit * chunk, min((unit + 1) * chunk, n)):
                if src[i] != 0:
                    total += 1
            cp[unit] = total

        host_parallelize(tally, units)
        var kept = 0
        for unit in range(units):  # small-loop(the task summaries)
            var amount = counts[unit]
            counts[unit] = kept
            kept += amount
        var out = List[Int64](unsafe_uninit_length=kept)
        var op = _I64P(unsafe_from_address=Int(out.unsafe_ptr()))

        def place(unit: Int) {imm chunk, imm n, imm src, imm cp, imm op}:
            var at = cp[unit]
            for i in range(unit * chunk, min((unit + 1) * chunk, n)):
                if src[i] != 0:
                    op[at] = Int64(i)
                    at += 1

        host_parallelize(place, units)
        _ = counts^
        return out^
    var out = List[Int64](unsafe_uninit_length=n)
    var op = _I64P(unsafe_from_address=Int(out.unsafe_ptr()))
    var units = names_tasks(n, n)
    var chunk = host_predict_chunk(max(1, n), units)

    def every(unit: Int) {imm chunk, imm n, imm op}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):
            op[i] = Int64(i)

    host_parallelize(every, units)
    return out^


struct NamesIntersection(Movable):
    """intersect_names' answer: `keep` (one 0 / 1 per name of every list, in the lists' order), `starts` (each list's
    first name; one more entry, the total), `subset` (1 when a list's length differs from the common count)."""
    var keep: List[UInt8]
    var starts: List[Int64]
    var subset: List[UInt8]
    var common: Int

    def __init__(out self):
        self.keep = List[UInt8]()
        self.starts = List[Int64]()
        self.subset = List[UInt8]()
        self.common = 0


def intersect_names(names: List[ScoreLabelKey], counts: List[Int]) raises -> NamesIntersection:
    """The names common to every list (module note). `names` holds the lists one after another, `counts` their
    lengths. The common names are the first list's distinct names found in every other list (pandas'
    Index.intersection of unique names, in the first list's order); a name of any list is kept when it is one of them."""
    var answer = NamesIntersection()
    var lists = len(counts)
    var total = 0
    answer.starts = List[Int64](length=lists + 1, fill=Int64(0))
    for j in range(lists):  # small-loop(the lists: a few modalities)
        if counts[j] < 0:
            raise Error("ValueError: intersect_names: counts must be nonnegative; got " + String(counts[j]))
        answer.starts[j] = Int64(total)
        total += counts[j]
    answer.starts[lists] = Int64(total)
    if total != len(names):
        raise Error("ValueError: intersect_names: counts add up to " + String(total) + " names; " + String(len(names))
            + " were given")
    answer.keep = List[UInt8](length=total, fill=UInt8(0))
    answer.subset = List[UInt8](length=lists, fill=UInt8(0))
    if lists == 0:
        return answer^
    var base = _KeyP(unsafe_from_address=Int(names.unsafe_ptr()))
    var first = counts[0]
    # in_all[r]: 1 while the first list's row r has been found in every list read so far
    var in_all = List[Int32](length=first, fill=Int32(1))
    var rows = List[Int32](length=first, fill=Int32(-1))
    if first > 0:
        for j in range(1, lists):  # driver-loop: over the lists after the first (a few modalities); each step parallel
            if counts[j] == 0:
                _fill_i32(Int(rows.unsafe_ptr()), first, -1)  # an empty list: no name is found in it
            else:
                var other = ScoreKeyIndex(Int(base + Int(answer.starts[j])), counts[j], False, False)
                _rows_in(other, Int(base), first, Int(rows.unsafe_ptr()))
                _ = other^
            _meet(Int(in_all.unsafe_ptr()), Int(rows.unsafe_ptr()), first)
    # the first list's own index: a name's first row there, so duplicates count once and every list reads one flag
    var own = ScoreKeyIndex(Int(base), first, False, False)
    if first > 0:
        _rows_in(own, Int(base), first, Int(rows.unsafe_ptr()))
    var common = _count_common(Int(in_all.unsafe_ptr()), Int(rows.unsafe_ptr()), first)
    answer.common = common
    for j in range(lists):  # driver-loop: over the lists (a few modalities); each step parallel
        var n = counts[j]
        if n != common:
            answer.subset[j] = UInt8(1)
        if n == 0 or first == 0:
            continue
        var found = List[Int32](length=n, fill=Int32(-1))
        _rows_in(own, Int(base + Int(answer.starts[j])), n, Int(found.unsafe_ptr()))
        _keep_into(Int(found.unsafe_ptr()), n, Int(in_all.unsafe_ptr()),
                   Int(answer.keep.unsafe_ptr()) + Int(answer.starts[j]))
        _ = found^
    _ = own^
    _ = in_all^
    _ = rows^
    _ = names
    return answer^


def _fill_i32(address: Int, count: Int, value: Int):
    """`count` int32 words at `address` set to `value`, split across the host's workers."""
    var dst = _I32P(unsafe_from_address=address)
    var units = names_tasks(count, count)
    var chunk = host_predict_chunk(max(1, count), units)

    def task(unit: Int) {imm chunk, imm count, imm dst, imm value}:
        for i in range(unit * chunk, min((unit + 1) * chunk, count)):
            dst[i] = Int32(value)

    host_parallelize(task, units)


def _meet(in_all: Int, rows: Int, count: Int):
    """in_all[r] = 0 where rows[r] is -1 (the name was not found in the list just read), split across workers."""
    var ap = _I32P(unsafe_from_address=in_all)
    var rp = _I32P(unsafe_from_address=rows)
    var units = names_tasks(count, count)
    var chunk = host_predict_chunk(max(1, count), units)

    def task(unit: Int) {imm chunk, imm count, imm ap, imm rp}:
        for r in range(unit * chunk, min((unit + 1) * chunk, count)):
            if Int(rp[r]) < 0:
                ap[r] = 0

    host_parallelize(task, units)


def _count_common(in_all: Int, rows: Int, count: Int) -> Int:
    """The distinct common names: the first list's rows that are their name's first row (rows[r] == r) and are found
    in every list. One count per task (parallel), then the few counts added."""
    if count == 0:
        return 0
    var ap = _I32P(unsafe_from_address=in_all)
    var rp = _I32P(unsafe_from_address=rows)
    var units = names_tasks(count, count)
    var chunk = host_predict_chunk(count, units)
    var flags = List[Int](length=units, fill=0)
    var fp = _IntP(unsafe_from_address=Int(flags.unsafe_ptr()))

    def task(unit: Int) {imm chunk, imm count, imm ap, imm rp, imm fp}:
        var total = 0
        for r in range(unit * chunk, min((unit + 1) * chunk, count)):
            if Int(rp[r]) == r and Int(ap[r]) != 0:
                total += 1
        fp[unit] = total

    host_parallelize(task, units)
    var common = 0
    for unit in range(units):  # small-loop(the task summaries)
        common += flags[unit]
    return common


def _keep_into(found: Int, count: Int, in_all: Int, keep: Int):
    """keep[i] = 1 where the list's name i is a common name (found in the first list at a row found in every list),
    split across workers."""
    var fd = _I32P(unsafe_from_address=found)
    var ap = _I32P(unsafe_from_address=in_all)
    var kp = _U8P(unsafe_from_address=keep)
    var units = names_tasks(count, count)
    var chunk = host_predict_chunk(max(1, count), units)

    def task(unit: Int) {imm chunk, imm count, imm fd, imm ap, imm kp}:
        for i in range(unit * chunk, min((unit + 1) * chunk, count)):
            var r = Int(fd[i])
            if r >= 0 and Int(ap[r]) != 0:
                kp[i] = UInt8(1)

    host_parallelize(task, units)


@always_inline
def _copy_cell(dst: Int, src: Int, dtype: Int, at: Int, frm: Int):
    """dst[at] = src[frm], both in `dtype` (the input's own: no conversion)."""
    if dtype == NAMES_F64:
        _F64P(unsafe_from_address=dst)[at] = _F64P(unsafe_from_address=src)[frm]
    else:
        _F32P(unsafe_from_address=dst)[at] = _F32P(unsafe_from_address=src)[frm]


def long_frame_into(values: Int, values_dtype: Int, rows: Int, cols: Int, bins: Int, bins_dtype: Int,
                    bins_out: Int, rows_out: Int, values_out: Int):
    """The long frame of a (rows, cols) table (module note), cell i = r * cols + c: bins_out[i] = bins[c] (in the
    bins' own dtype, np.tile's), rows_out[i] = r (int64), values_out[i] = values[r, c] (in the values' own dtype,
    reshape(-1)'s). Every cell is its own unit, split across the host's workers.
    (Audit 2026-12-09: the outputs keep the inputs' dtypes, as the old `_ripley_frames` did; the lane's first form
    widened both to float64.)"""
    var cells = rows * cols
    var units = names_tasks(cells, cells)
    var chunk = host_predict_chunk(max(1, cells), units)
    var ro = _I64P(unsafe_from_address=rows_out)

    def task(unit: Int) {imm chunk, imm cells, imm cols, imm ro, imm values, imm values_dtype, imm bins, imm bins_dtype, imm bins_out, imm values_out}:
        for i in range(unit * chunk, min((unit + 1) * chunk, cells)):
            _copy_cell(bins_out, bins, bins_dtype, i, i % cols)
            ro[i] = Int64(i // cols)
            _copy_cell(values_out, values, values_dtype, i, i)

    host_parallelize(task, units)
