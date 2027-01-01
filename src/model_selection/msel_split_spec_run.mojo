# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SPLITTER SPEC (lane mf-split5, 2026-11-23): one of OUR splitters as
typed words, and the folds a member fit computes from them over its own rows.

A meta-estimator (Stacking, CalibratedClassifierCV, the search kind) or an
x_linear CV member whose `cv` is one of our splitters reads the splitter ONCE
at UNPACK into a `MselSplitSpec` (bindings/msel_split_spec_unpack.mojo
`msel_split_spec_of`: the same stored fields, the same seed read and the same
entries the public split door reads for `split`). Each FIT then calls
`msel_spec_sides` over its own n rows, its int32 class codes and its group
codes, which makes the splits with THE SAME plan and fill the public door
uses (bindings/msel_split_plan_run.mojo: `msel_plan_<splitter>` and
`msel_split_fill`; a repeat is `msel_plan_repeat`, the sizes of the shuffle
family `msel_shuffle_sizes_run`): one body, two callers. The refusals are
the door's, in its words and order; a splitter warning (StratifiedKFold's
"least populated class") is returned as its operands for the caller's fit
notice.

Groups: the public door takes them from `split(X, y, groups)`. A member fit
takes them from its call (`MemberCall.groups`, int32 or int64 ids, encoded in
sorted order here as the label encoder sorts them); Stacking and
CalibratedClassifierCV hand their splitter none (scikit-learn's
`cross_val_predict(..., cv=cv)` and `cv.split(X, y)` pass no groups), so a
group splitter there is refused in scikit-learn's own words, "The 'groups'
parameter should not be None.", as the door refuses it.

No Python object is read, built or called here.
"""
from std.builtin.sort import sort
from std.collections import Dict
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.member_store import MemberStore
from core.entry_table import EntryRef, entry_ref_unresolved
from core.label_encode import host_unique_inverse, LABEL_KIND_F64
from model_selection.msel_split_plan_run import (
    MselSplitPlan, MselCodes, msel_split_fill, msel_code_counts, MSEL_LABELS_SORTED, msel_plan_kfold,
    msel_plan_stratified, msel_plan_group_kfold, msel_plan_strat_group, msel_plan_time_series, msel_plan_shuffle,
    msel_plan_group_shuffle, msel_plan_strat_shuffle, msel_plan_select, msel_plan_group_set,
    msel_plan_leave_one_out, msel_plan_leave_p_out, msel_repeated_check, msel_plan_repeat,
    msel_shuffle_sizes_run,
)
# lane w1090h: a fit's labels in a device slot under a stratifying splitter
from core.fold_x_word import fold_x_slot, fold_x_word
from core.prep_entry_table import xp_transport_call
from core.resident_upload_count import handoff_crossing_note  # lane w1090i: `msel_codes_listed`
from core.transport_abi import XP_DEV_FREE
from core.xp_dev_codes import XP_DEV_LABEL_CODES
from model_selection.msel_split_plan_run import (
    MselProg, msel_prog_run_slots, msel_prog_store, msel_prog_store_is, msel_stratified_on_slot,
)
# lane caps-behind-c: StratifiedKFold's codes kept by the caller-held resident scope (the deleted door's slot)
from model_selection.msel_scope_codes import msel_scope_codes_slot

# The spec words (MSEL_SPEC_*, msel_spec_stratified / _has_n_splits / _grouped), MselSplitSpec and MselSides moved
# unchanged to core/msel_split_words.mojo (lane untangle-front, 2026-12-09: core/member_schema_state.mojo's record holds
# a cv spec, and shared code never imports family or stack code); imported back for every caller that names them here.
from core.msel_split_words import (
    MSEL_SPEC_NONE, MSEL_SPEC_KFOLD, MSEL_SPEC_STRATIFIED_KFOLD, MSEL_SPEC_GROUP_KFOLD,
    MSEL_SPEC_STRATIFIED_GROUP_KFOLD, MSEL_SPEC_TIME_SERIES, MSEL_SPEC_LOO, MSEL_SPEC_LPO, MSEL_SPEC_LOGO,
    MSEL_SPEC_LPGO, MSEL_SPEC_PREDEFINED, MSEL_SPEC_SHUFFLE, MSEL_SPEC_GROUP_SHUFFLE, MSEL_SPEC_STRATIFIED_SHUFFLE,
    MSEL_SPEC_REPEATED_KFOLD, MSEL_SPEC_REPEATED_STRATIFIED_KFOLD, MSEL_SPEC_LISTED, msel_spec_stratified,
    msel_spec_has_n_splits, msel_spec_grouped, MselSplitSpec, MselSides, MselSeed, MselSplitRoute, MselSizeWord,
    msel_size_none, msel_split_route_none,
)

comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]

comptime _CHUNK = 64
comptime _INDEX_SPAN = 16777216


struct MselGroupCodes(Movable):
    """A fit's group ids as sorted-order int32 codes (the label encoder's
    order): `codes` one per row, `values` the distinct ids in sorted order.
    `given` False: the fit has no groups."""

    var codes: List[Int32]
    var values: List[Int]
    var n: Int
    var given: Bool

    def __init__(out self):
        self.codes = List[Int32]()
        self.values = List[Int]()
        self.n = 0
        self.given = False

    def m(self) -> Int:
        return len(self.values)

    def view(self) -> MselCodes:
        return MselCodes(Int(self.codes.unsafe_ptr()), self.n, len(self.values))

    def text(self) -> String:
        """The encoder's classes as the door's message prints them (a list
        of Python ints)."""
        var out = String("[")
        for g in range(len(self.values)):  # small-loop(the distinct group ids, for a refusal's words)
            if g > 0:
                out += ", "
            out += String(self.values[g])
        out += "]"
        return out^


def msel_group_codes_run(address: Int, wide: Bool, n: Int) raises -> MselGroupCodes:
    """The n group ids at `address` (int64 when `wide`, else int32) as
    sorted-order codes: the distinct ids sorted, then each row's rank by a
    binary search, rows split across the host's workers."""
    var ids = List[Int](length=n, fill=0)
    if wide:
        var src = _I64P(unsafe_from_address=address)
        for i in range(n):  # small-loop(one read per row of the ids, once per fit)
            ids[i] = Int(src[unsafe_offset=i])
    else:
        var src32 = _I32P(unsafe_from_address=address)
        for i in range(n):  # small-loop(one read per row of the ids, once per fit)
            ids[i] = Int(src32[unsafe_offset=i])
    return msel_group_codes_of(ids)


def msel_group_codes_of(ids: List[Int]) raises -> MselGroupCodes:
    """`msel_group_codes_run` of group ids held as a list."""
    var n = len(ids)
    var out = MselGroupCodes()
    out.given = True
    out.n = n
    if n == 0:
        return out^
    var sorted_ids = ids.copy()
    sort(sorted_ids)
    for i in range(n):  # small-loop(the distinct ids of the sorted copy)
        if i == 0 or sorted_ids[i] != sorted_ids[i - 1]:
            out.values.append(sorted_ids[i])
    out.codes = List[Int32](length=n, fill=Int32(0))
    var m = len(out.values)
    var values_at = Int(out.values.unsafe_ptr())
    var ids_at = Int(ids.unsafe_ptr())
    var codes_at = Int(out.codes.unsafe_ptr())
    var tasks = host_predict_task_count_work(n, n)
    var chunk = host_predict_chunk(n, tasks)

    def rank(worker: Int) {imm values_at, imm ids_at, imm codes_at, imm chunk, imm n, imm m}:
        var values = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=values_at)
        var rows = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=ids_at)
        var dst = _I32P(unsafe_from_address=codes_at)
        var begin = worker * chunk
        var end = min(begin + chunk, n)
        for i in range(begin, end):
            var lo = 0
            var hi = m - 1
            var v = rows[unsafe_offset=i]
            while lo < hi:  # small-loop(a binary search over the distinct ids)
                var mid = (lo + hi) // 2
                if values[unsafe_offset=mid] < v:
                    lo = mid + 1
                else:
                    hi = mid
            dst[unsafe_offset=i] = Int32(lo)

    host_parallelize(rank, tasks)
    _ = len(ids)  # read through its address by the workers above
    return out^


# MselSides: core/msel_split_words.mojo (lane untangle-front, moved unchanged; imported above).


def msel_spec_slot_ok(spec: MselSplitSpec, mode: Int, vendor: Int) -> Bool:
    """Whether `msel_spec_sides` and `msel_spec_sides_targets` take THIS splitter's labels as THE FOLD X WORD of a device
    slot (their `codes` / `y` below 0; lane w1090h) for a fit whose slot lies in the store of the numeric mode `mode` and
    the vendor `vendor`: any splitter of the rows alone (it reads no label), and a stratifying one whose programs read
    that store (model_selection/msel_split_plan_run.mojo `msel_prog_store_is`). Asked once by a fit handed y in a slot
    under a splitter; never raises."""
    return not msel_spec_stratified(spec.kind) or msel_prog_store_is(spec.route, mode, vendor)


def msel_codes_listed(route: MselSplitRoute, slot: Int, n: Int, classes: Int) raises -> List[Int32]:
    """THE PER-CLASS ROW LISTING of the n int32 class codes in the program store's slot `slot`, and the codes a splitter's
    host statements read, taken from it (lane w1090h: a fit's y lent from a device slot under a stratifying splitter
    whose plan is drawn on the host). ONE program over the slot where it lies: a stable `group_sort` by code (the rows
    class by class, each class's in ascending row order, and the classes' offsets), whose n row numbers and classes + 1
    offsets come home, as StratifiedShuffleSplit's own plan brings them of a host y (`msel_plan_strat_shuffle`). No word
    of the slot is downloaded: the code of row ORD[j] is the class whose run of the listing holds j, written here by host
    tasks over runs of the listing (a task its own rows of it: every row is in one run). The plan is then drawn by the
    statements that draw it of a host y, on the same codes: the same folds. A code outside [0, classes) is refused in
    the stored-code helpers' words. Once per fit; nothing per fold. The listing holds a word a row of y, so it is
    counted as one array brought home (lane w1090i; core/resident_upload_count.mojo `handoff_crossing_note`)."""
    var codes = List[Int32](length=max(n, 1), fill=Int32(0))
    if n <= 0 or classes <= 0:
        return codes^
    handoff_crossing_note()
    var prog = MselProg()
    # (the slot is the program's input, copied device to device into its arena: this host address is not read)
    var key = prog.put_i32(Int(codes.unsafe_ptr()), n)
    var off_slot = prog.alloc(classes + 1)
    var off = prog.want(off_slot, classes + 1)
    var ord_slot = prog.alloc(n)
    var ordr = prog.want(ord_slot, n)
    prog.stage("group_sort", 1, [key, n, classes, off_slot, ord_slot])
    var arena = msel_prog_run_slots(route, prog, [slot])
    var order = arena.i32_words(ordr, n)
    var offsets = arena.i32_words(off, classes + 1)
    if Int(offsets[classes]) != n:
        raise Error("first_seen_i32: code out of range")
    var codes_at = Int(codes.unsafe_ptr())
    var order_at = Int(order.unsafe_ptr())
    var offsets_at = Int(offsets.unsafe_ptr())
    var tasks = max(host_predict_task_count_work(n, n), 1)
    var chunk = host_predict_chunk(n, tasks)

    def place(t: Int) {imm codes_at, imm order_at, imm offsets_at, imm chunk, imm n, imm classes}:
        var into = _I32P(unsafe_from_address=codes_at)
        var rows = _I32P(unsafe_from_address=order_at)
        var starts = _I32P(unsafe_from_address=offsets_at)
        var begin = t * chunk
        var end = min(begin + chunk, n)
        if begin >= end:
            return
        # the class whose run holds `begin`: the last one that starts at or before it (a binary search over the offsets)
        var lo = 0
        var hi = classes - 1
        while lo < hi:  # small-loop(a binary search over the classes' offsets)
            var mid = (lo + hi + 1) // 2
            if Int(starts[unsafe_offset=mid]) <= begin:
                lo = mid
            else:
                hi = mid - 1
        var c = lo
        for j in range(begin, end):  # native input marshaling: this task's part of the listing
            while c + 1 < classes and Int(starts[unsafe_offset=c + 1]) <= j:  # small-loop(the classes that end before j)
                c += 1
            into[unsafe_offset=Int(rows[unsafe_offset=j])] = Int32(c)

    host_parallelize(place, tasks)
    _ = len(order)  # read through their addresses by the tasks above
    _ = len(offsets)
    _ = arena^
    return codes^


def _take(route: MselSplitRoute, var plan: MselSplitPlan, mut sides: MselSides) raises:
    """One plan's splits into `sides`: its warning's operand (the plan's own: `MselSplitPlan.least`), one int64
    (train, test) pair per split sized by the plan, the plan's fill."""
    if plan.warned:
        sides.least.append(plan.least)
    var first = sides.splits()
    for s in range(plan.splits()):  # driver-loop: over the plan's splits (one pair of sides each)
        sides.train.append(List[Int64](length=max(plan.train_sizes[s], 1), fill=Int64(0)))
        sides.test.append(List[Int64](length=max(plan.test_sizes[s], 1), fill=Int64(0)))
    for s in range(plan.splits()):  # driver-loop: over the plan's splits (their final addresses)
        plan.train_dst.append(Int(sides.train[first + s].unsafe_ptr()))
        plan.test_dst.append(Int(sides.test[first + s].unsafe_ptr()))
    msel_split_fill(route, plan)
    # The sides hold max(size, 1) words: trim each to the plan's size.
    for s in range(plan.splits()):  # driver-loop: over the plan's splits (their exact lengths)
        sides.train[first + s].resize(plan.train_sizes[s], Int64(0))
        sides.test[first + s].resize(plan.test_sizes[s], Int64(0))


def _present_codes(codes: Int, n: Int, classes: Int, mut dst: List[Int32]) -> Int:
    """The n codes renumbered over the classes they hold, in sorted order
    (the label encoder's classes of this fit's labels: a class a caller's
    code space has but these rows lack is not one). Returns the count."""
    var src = _I32P(unsafe_from_address=codes)
    var seen = List[Int32](length=max(classes, 1), fill=Int32(-1))
    for i in range(n):  # small-loop(one mark per row)
        var c = Int(src[unsafe_offset=i])
        if c >= 0 and c < classes:
            seen[c] = 0
    var m = 0
    for c in range(classes):  # small-loop(the held classes, in order)
        if seen[c] == 0:
            seen[c] = Int32(m)
            m += 1
    dst = List[Int32](length=max(n, 1), fill=Int32(0))
    for i in range(n):  # small-loop(one renumbering per row)
        dst[i] = seen[Int(src[unsafe_offset=i])]
    return m


def _combinations(m: Int, r: Int) raises -> List[List[Int]]:
    """itertools.combinations(range(m), r), in its lexicographic order."""
    if r < 0:
        raise Error("r must be non-negative")
    var out = List[List[Int]]()
    if r > m:
        return out^
    var combo = List[Int](capacity=max(r, 1))
    for i in range(r):  # small-loop(the first combination)
        combo.append(i)
    while True:  # driver-loop: over the combinations
        out.append(combo.copy())
        var at = r - 1
        while at >= 0 and combo[at] == m - r + at:  # small-loop(the last position that can still move)
            at -= 1
        if at < 0:
            break
        combo[at] += 1
        for j in range(at + 1, r):  # small-loop(the positions after it)
            combo[j] = combo[j - 1] + 1
    return out^


def msel_spec_sides(spec: MselSplitSpec, n: Int, codes: Int, classes: Int,
                    groups: MselGroupCodes) raises -> MselSides:
    """RUN: the splits of `spec` over THIS fit's n rows (int32 class codes at
    `codes` over `classes`, 0 when the caller has none; `groups` the fit's
    group codes), by the public door's plans and fill, with its refusals in
    its words.
    THE CODES IN A DEVICE SLOT (lane w1090h; core/member_abi.mojo MEMBER_DEVICE_Y_FIT): `codes` below 0 is THE FOLD X
    WORD of the slot the n int32 codes lie in, a fit's y lent from a device beside its X; the caller hands one only where
    `msel_spec_slot_ok` holds. A splitter of the rows alone reads none of it. StratifiedKFold and its repeated form read
    the slot where it lies, as they read a caller-held scope's (`msel_plan_stratified`'s `kept_slot`: the class sizes and
    first rows come home, 2 classes + 1 words, then each fold's rows), wherever the fold program takes the fit
    (`msel_stratified_on_slot`). StratifiedShuffleSplit, StratifiedGroupKFold and a StratifiedKFold past the fold
    program's bounds draw their plans on the host from each class's rows: for them the per-class row listing comes home
    (`msel_codes_listed`: n row numbers and the classes' offsets, the listing StratifiedShuffleSplit's plan brings of any
    y) and the statements below read the classes off it. Either way the folds are the ones a host y gives, and no word of
    the slot is downloaded. One compare for host codes."""
    var route = spec.route
    var kind = spec.kind
    var sides = MselSides()
    if msel_spec_grouped(kind):
        if not groups.given:
            raise Error("The 'groups' parameter should not be None.")
        if groups.n != n:
            raise Error("groups has " + String(groups.n) + " labels for " + String(n) + " samples")
    if msel_spec_stratified(kind) and codes == 0:
        raise Error("RuntimeError: mojolearn: a stratified splitter was given no class codes")
    var codes_at = codes
    var kept_slot = -1  # the slot StratifiedKFold's programs read the codes in (-1: host codes)
    var listed = List[Int32]()
    if codes < 0:
        codes_at = 0
        if msel_spec_stratified(kind):
            var plain = kind == MSEL_SPEC_STRATIFIED_KFOLD or kind == MSEL_SPEC_REPEATED_STRATIFIED_KFOLD
            if plain and msel_stratified_on_slot(route, MselCodes(codes, n, classes), MSEL_LABELS_SORTED, spec.k):
                kept_slot = fold_x_slot(codes)
                codes_at = codes  # (a program's input address beside its slot: never read)
            else:
                listed = msel_codes_listed(route, fold_x_slot(codes), n, classes)
                codes_at = Int(listed.unsafe_ptr())
    var labels = MselCodes(codes_at, n, classes)
    if kind == MSEL_SPEC_KFOLD:
        _take(route, msel_plan_kfold(route, n, spec.k, spec.shuffle, spec.seed), sides)
    elif kind == MSEL_SPEC_STRATIFIED_KFOLD:
        if spec.shuffle and spec.seed.bad:
            # The door's order: the class-size refusal, then the seed's.
            _ = msel_plan_stratified(route, labels, MSEL_LABELS_SORTED, spec.k, False, spec.seed, kept_slot)
            _ = spec.seed.rng()
        # lane caps-behind-c: inside a caller-held resident scope the codes slot is the scope's (found on a later
        # split of the same labels: nothing goes up); -1 outside one (one probe and one atomic load)
        var kept = kept_slot
        if kept < 0:
            kept = msel_scope_codes_slot(route, labels, MSEL_LABELS_SORTED, spec.k)
        _take(route, msel_plan_stratified(route, labels, MSEL_LABELS_SORTED, spec.k, spec.shuffle, spec.seed, kept),
              sides)
    elif kind == MSEL_SPEC_GROUP_KFOLD:
        _take(route, msel_plan_group_kfold(route, groups.view(), spec.k, spec.shuffle, spec.seed), sides)
    elif kind == MSEL_SPEC_STRATIFIED_GROUP_KFOLD:
        _take(route, msel_plan_strat_group(route, n, labels, MSEL_LABELS_SORTED, groups.view(), spec.k, spec.shuffle,
                                           spec.seed), sides)
    elif kind == MSEL_SPEC_TIME_SERIES:
        var plan = msel_plan_time_series(n, spec.k, spec.ts, spec.has_ts, spec.gap, spec.max_train)
        if spec.max_train_unread and plan.splits() > 0:
            # The door's order (`msel_time_series_split`): the plan's refusals
            # first, then an unreadable max_train_size, only for a split.
            raise Error(spec.max_train_refusal)
        _take(route, plan^, sides)
    elif kind == MSEL_SPEC_LOO:
        _take(route, msel_plan_leave_one_out(n), sides)
    elif kind == MSEL_SPEC_LPO:
        _take(route, msel_plan_leave_p_out(n, spec.k), sides)
    elif kind == MSEL_SPEC_LOGO:
        var m = groups.m()
        if m <= 1:
            raise Error("The groups parameter contains fewer than 2 unique groups (" + groups.text() + "). "
                        + "LeaveOneGroupOut expects at least 2.")
        var wants = List[Int](capacity=m)
        for g in range(m):  # small-loop(one split per group, in sorted group order)
            wants.append(g)
        _take(route, msel_plan_select(route, groups.view(), wants, True, List[Int]()), sides)
    elif kind == MSEL_SPEC_LPGO:
        var m = groups.m()
        if spec.k >= m:
            raise Error("The groups parameter contains fewer than (or equal to) n_groups (" + String(spec.k)
                        + ") numbers of unique groups (" + groups.text() + ").")
        var counts = msel_code_counts(route, groups.view())
        var combos = _combinations(m, spec.k)
        for c in range(len(combos)):  # driver-loop: over the combinations of groups (one split each)
            var size = 0
            for i in range(len(combos[c])):  # small-loop(the chosen groups of one combination)
                size += Int(counts[combos[c][i]])
            _take(route, msel_plan_group_set(route, groups.view(), combos[c], size), sides)
    elif kind == MSEL_SPEC_PREDEFINED:
        var view = MselCodes(Int(spec.folds.unsafe_ptr()), len(spec.folds), spec.fold_classes)
        _take(route, msel_plan_select(route, view, spec.wants, True, List[Int]()), sides)
        _ = len(spec.folds)  # the select read the codes through their address
    elif kind == MSEL_SPEC_SHUFFLE:
        var sizes = msel_shuffle_sizes_run(n, spec.test, spec.train, spec.sum_over, spec.sum_text)
        _take(route, msel_plan_shuffle(route, n, spec.k, sizes[0], sizes[1], spec.seed), sides)
    elif kind == MSEL_SPEC_GROUP_SHUFFLE:
        var sizes = msel_shuffle_sizes_run(groups.m(), spec.test, spec.train, spec.sum_over, spec.sum_text)
        _take(route, msel_plan_group_shuffle(route, groups.view(), spec.k, sizes[0], sizes[1], spec.seed), sides)
    elif kind == MSEL_SPEC_STRATIFIED_SHUFFLE:
        var held = List[Int32]()
        var m = _present_codes(codes_at, n, classes, held)
        var sizes = msel_shuffle_sizes_run(n, spec.test, spec.train, spec.sum_over, spec.sum_text)
        _take(route, msel_plan_strat_shuffle(route, MselCodes(Int(held.unsafe_ptr()), n, m), spec.k, sizes[0],
                                             sizes[1], spec.seed), sides)
        _ = len(held)  # the plan and its fill read the codes through their address
    elif kind == MSEL_SPEC_REPEATED_KFOLD or kind == MSEL_SPEC_REPEATED_STRATIFIED_KFOLD:
        msel_repeated_check(spec.seed)
        var stratified = kind == MSEL_SPEC_REPEATED_STRATIFIED_KFOLD
        for r in range(spec.repeats):  # driver-loop: over repeats (one plan and one fill each, as the door)
            _take(route, msel_plan_repeat(route, n, labels, MSEL_LABELS_SORTED, spec.k, stratified, spec.seed, r,
                                          kept_slot), sides)
    elif kind == MSEL_SPEC_LISTED:
        for s in range(len(spec.listed_test)):  # driver-loop: over the user's pairs (copies)
            sides.train.append(spec.listed_train[s].copy())
            sides.test.append(spec.listed_test[s].copy())
        msel_sides_within(sides, n)
    else:
        raise Error("RuntimeError: mojolearn: a splitter spec of unknown kind " + String(kind))
    _ = len(groups.codes)  # the plans and fills read the group codes through their address
    _ = len(listed)  # (the listed codes too)
    return sides^


def _counted_from_zero(mut rows: List[Int64], n: Int) -> Int:
    """One side's row numbers of n rows, each below 0 counted from the end; the place of the first that is no row, -1:
    none."""
    for i in range(len(rows)):  # native input marshaling: one side's row numbers
        var row = Int(rows[i])
        if row < -n or row >= n:
            return i
        if row < 0:
            rows[i] = Int64(row + n)
    return -1


def msel_sides_within(mut sides: MselSides, n: Int) raises:
    """THE ONE CHECK OF GIVEN FOLDS (audit w1073a): folds a caller gave, as a list of index pairs (MSEL_SPEC_LISTED) or one
    by one (model_selection/msel_member_splits.mojo `msel_record_sides`), against the n rows of the fit that reads them, so
    no estimator reads or marks a row that is not there. A number is read as NumPy reads it in scikit-learn's X[train]:
    below 0 from the end, and past either end refused in its words. Once per fit given such folds, a side a host task."""
    var count = 2 * sides.splits()
    if count == 0:
        return
    var at = List[Int](length=count, fill=-1)
    var held = 0
    for s in range(sides.splits()):  # small-loop(the folds: their rows counted, for the split)
        held += len(sides.train[s]) + len(sides.test[s])

    def check(t: Int) {mut sides, mut at, imm n}:
        if t % 2 == 0:
            at[t] = _counted_from_zero(sides.train[t // 2], n)
        else:
            at[t] = _counted_from_zero(sides.test[t // 2], n)

    host_parallelize(check, count, held)
    for t in range(count):  # small-loop(the folds' sides: the first refusal)
        if at[t] >= 0:
            var row = sides.train[t // 2][at[t]] if t % 2 == 0 else sides.test[t // 2][at[t]]
            raise Error("IndexError: index " + String(row) + " is out of bounds for axis 0 with size " + String(n))


def msel_listed_sides_of_words(at: Int, count: Int) raises -> MselSides:
    """THE PRECOMPUTED FOLDS' ONE READER (lane parity-large-c, G18; the C form of origin/main
    bindings/msel_split_door.mojo `msel_index_pairs` / `msel_iterable_cv`: a cv given as a list or tuple of (train,
    test) index pairs, copied once into an `_IterableCV`): `count` float64 words at `at`, THE FOLDS WORDS
      [P, n_train_0 .. n_train_{P-1}, n_test_0 .. n_test_{P-1}, every pair's train rows end to end, every pair's test
       rows end to end]
    (the `folds` value of `_IterableCV`'s construction, which the C value kind of a list of index pairs packs: WIRING
    W6), as the sides of P splits (int64 rows as given: Python's `array('q', values)`, an index outside the rows
    refused where it is used, as Python's indexing refuses it). A word that is not an int is read as Python's int() of
    it (its words for NaN and infinity). Refused in words: a malformed layout. Once per construction; one pass over the
    rows."""
    if count < 1:
        # (scikit-learn's words for a cv that yields no split)
        raise Error("ValueError: No fits were performed. Was the CV iterator empty? Were there no candidates?")
    var w = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=at)
    var pairs = Int(w[unsafe_offset=0])
    if pairs < 0 or 1 + 2 * pairs > count:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an _IterableCV's folds words are malformed (pair count " + String(pairs) + ")")
    var total = 1 + 2 * pairs
    for s in range(2 * pairs):  # small-loop(the pairs' side counts)
        var c = Int(w[unsafe_offset=1 + s])
        if c < 0:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an _IterableCV's folds words are malformed (a negative side count)")
        total += c
    if total != count:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an _IterableCV's folds words are malformed (" + String(count) + " words, the counts "
            + "say " + String(total) + ")")
    var sides = MselSides()
    var cursor = 1 + 2 * pairs
    for half in range(2):  # small-loop(the train sides, then the test sides)
        for s in range(pairs):  # driver-loop: over the pairs (their rows, copied once)
            var c = Int(w[unsafe_offset=1 + half * pairs + s])
            var rows = List[Int64](capacity=c)
            for i in range(c):  # driver-loop: over one side's rows (once per construction)
                var v = w[unsafe_offset=cursor + i]
                if v != v:
                    raise Error("ValueError: cannot convert float NaN to integer")
                if v - v != 0.0:
                    raise Error("OverflowError: cannot convert float infinity to integer")
                if v > 9.2e18:
                    raise Error("OverflowError: signed integer is greater than maximum")  # array('q')'s words
                if v < -9.2e18:
                    raise Error("OverflowError: signed integer is less than minimum")
                rows.append(Int64(Int(v)))
            cursor += c
            if half == 0:
                sides.train.append(rows^)
            else:
                sides.test.append(rows^)
    return sides^


struct MselTargetCodes(Movable):
    """A regressor's targets as the splitter door's label encoder codes them
    (`msel_target_codes_run`): one int32 code per row, `m` distinct values."""

    var codes: List[Int32]
    var m: Int

    def __init__(out self):
        self.codes = List[Int32]()
        self.m = 0


#: THE GIVEN y's element types (`msel_target_codes_run`'s `given_dtype`):
#: the values of core/member_abi.mojo's MEMBER_F64 / MEMBER_I32 / MEMBER_I64
#: (this module does not import the member ABI; checks/native_tests/
#: msel_search_run.mojo case 20 asserts the values are equal). Any other:
#: not given.
comptime MSEL_GIVEN_F64 = 1
comptime MSEL_GIVEN_I32 = 2
comptime MSEL_GIVEN_I64 = 3


def msel_target_codes_run(y: Int, n: Int, given: Int, given_dtype: Int) raises -> MselTargetCodes:
    """RUN (lanes mf-del5, mf-tail5): a regressor's n targets as sorted-order
    int32 codes, the labels the splitter door makes of a regressor's y for a
    stratified splitter (bindings/msel_split_door.mojo `_strat_labels`:
    `msel_label_codes`, MSEL_LABELS_SORTED: np.unique's inverse over the y
    it was GIVEN). `given` (0: none) is that y as the caller's UNPACK was
    given it (`given_dtype`: MSEL_GIVEN_F64 / _I32 / _I64 words; core/
    member_abi.mojo `MemberCall.y_given`); without it the float32 targets at
    `y` are the given y. Either is widened to float64 across the host cores
    (exact for float32, int32 and |int64| <= 2^53, the door's float64 order),
    then coded by core/label_encode.mojo `host_unique_inverse` (parallel;
    -0.0 and +0.0 are one value): two float64 targets equal in float32 stay
    two classes, as at the door. A NaN target is refused in check_array's
    words."""
    var out = MselTargetCodes()
    out.codes = List[Int32](length=max(n, 1), fill=Int32(0))
    if n <= 0:
        return out^
    var wide = List[Float64](length=n, fill=0.0)
    var classes = List[UInt64](length=n, fill=UInt64(0))
    var wide_at = Int(wide.unsafe_ptr())
    var tasks = host_predict_task_count_work(n, n)
    var chunk = host_predict_chunk(n, tasks)
    var kind = given_dtype if given != 0 else 0

    def widen(t: Int) {imm y, imm given, imm kind, imm wide_at, imm chunk, imm n}:
        var dst = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=wide_at)
        var begin = t * chunk
        var end = min(begin + chunk, n)
        if kind == MSEL_GIVEN_F64:
            var src64 = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=given)
            for i in range(begin, end):
                dst[unsafe_offset=i] = src64[unsafe_offset=i]
        elif kind == MSEL_GIVEN_I64:
            var srci64 = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=given)
            for i in range(begin, end):
                dst[unsafe_offset=i] = Float64(srci64[unsafe_offset=i])
        elif kind == MSEL_GIVEN_I32:
            var srci32 = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=given)
            for i in range(begin, end):
                dst[unsafe_offset=i] = Float64(srci32[unsafe_offset=i])
        else:
            var src = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=y)
            for i in range(begin, end):
                dst[unsafe_offset=i] = Float64(src[unsafe_offset=i])

    host_parallelize(widen, max(tasks, 1))
    var m = host_unique_inverse(MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=wide_at), n,
                                LABEL_KIND_F64,
                                MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=Int(classes.unsafe_ptr())),
                                MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(out.codes.unsafe_ptr())))
    _ = len(wide)  # read through its address by the workers and the encoder above
    _ = len(classes)
    if m < 0:
        raise Error("Input y contains NaN.")
    out.m = m
    return out^


def msel_spec_sides_targets(spec: MselSplitSpec, n: Int, y: Int, given: Int, given_dtype: Int,
                            groups: MselGroupCodes, columns: Int = 1) raises -> MselSides:
    """`columns` (lane w708): y's columns; a stratified splitter takes one (its words below), every other splitter
    any count. RUN (lanes mf-del5, mf-tail5): `msel_spec_sides` for a REGRESSOR's
    fit (no class codes; its n float32 targets at `y`, and the y it was
    given at `given`, 0: none, `msel_target_codes_run`). A stratified
    splitter stratifies on the targets' values, as the splitter door does
    with a regressor's y: continuous targets meet its refusal ("n_splits=
    ... cannot be greater than the number of members in each class.") or
    its least-populated warning in its words, repeated values its folds.
    Any other splitter reads no labels."""
    if not msel_spec_stratified(spec.kind):
        return msel_spec_sides(spec, n, 0, 0, groups)
    if columns > 1:
        # the splitter door's refusal (model_selection/split_member.mojo): the codes below would read y's first n words
        raise Error("ValueError: Supported target types are: ('binary', 'multiclass'). Got a 2-D y of "
                    + String(columns) + " columns instead.")
    if y == 0 and given == 0:
        # lane w734: a fit without y (GraphicalLassoCV) has no labels to code
        raise Error("ValueError: a stratified cv splitter reads y, and this fit has none; give a splitter of the rows "
                    + "alone (KFold, ShuffleSplit)")
    if y < 0:
        # (lane w1090h) THE TARGETS IN A DEVICE SLOT (`y` THE FOLD X WORD of n float32 targets, no given y: the caller
        # hands one only where `msel_spec_slot_ok` holds): coded where they lie by the label-coding launch in its form for
        # numbers (x_prep/label_codes_device.mojo LABEL_WORDS_NUMBERS: np.unique of the values widened exactly, the
        # codes `msel_target_codes_run` makes of host words; the count comes home, the distinct values stay), then split
        # as class codes in a slot are (`msel_spec_sides`). Both slots are freed here, the codes' after the plan read it.
        if given != 0:
            raise Error("RuntimeError: mojolearn: a stratified splitter was handed targets in a device slot beside a given y")
        var store = msel_prog_store(spec.route)
        var said = List[Int64](length=2, fill=Int64(0))
        var at: List[Int] = [Int(said.unsafe_ptr())]
        # (the kind word 2 is x_prep/label_codes_device.mojo LABEL_WORDS_NUMBERS: that module is the device library's)
        var coded_slot = xp_transport_call(store, XP_DEV_LABEL_CODES, at, [fold_x_slot(y), n, 2])
        if coded_slot < 0:
            raise Error("Input y contains NaN.")
        var classes = Int(said[0])  # (written through its address above)
        var failure = String("")
        var answer = MselSides()
        try:
            _ = xp_transport_call(store, XP_DEV_FREE, List[Int](), [Int(said[1])])  # (the distinct values: not read)
            answer = msel_spec_sides(spec, n, fold_x_word(coded_slot), classes, groups)
        except error:
            failure = String(error)
        try:
            _ = xp_transport_call(store, XP_DEV_FREE, List[Int](), [coded_slot])
        except free_error:
            if failure.byte_length() == 0:
                failure = String(free_error)
        if failure.byte_length() > 0:
            raise Error(failure)
        return answer^
    var coded = msel_target_codes_run(y, n, given, given_dtype)
    var sides = msel_spec_sides(spec, n, Int(coded.codes.unsafe_ptr()), coded.m, groups)
    _ = len(coded.codes)  # the plans and fills read the codes through their address
    return sides^


def msel_joined_row_codes(rows_text: List[String]) raises -> MselTargetCodes:
    """RUN (lane mf-rows8d): a MULTI-OUTPUT target's rows as the class codes
    StratifiedShuffleSplit stratifies on (sklearn 1.9
    model_selection/_split.py lines 2341-2348: each row's
    `" ".join(row.astype("str"))`, then `np.unique(..., return_inverse=True)`):
    `rows_text` holds each row's joined words (the caller's), the codes are
    their ranks among the distinct strings in sorted order (NumPy's unicode
    order is code-point order, UTF-8 byte order here). Two rows whose joined
    strings are equal are one class, as there (labels holding a space may
    join alike). The distinct strings are found in one hash pass over the
    rows (serial by nature: one dictionary), sorted once, and the rows coded
    across the host cores."""
    var n = len(rows_text)
    var out = MselTargetCodes()
    out.codes = List[Int32](length=max(n, 1), fill=Int32(0))
    if n == 0:
        return out^
    var first_of = Dict[String, Int]()
    var provisional = List[Int](length=n, fill=0)
    var distinct = List[String]()
    for i in range(n):  # small-loop(one dictionary probe per row, once per fit: the distinct joined rows)
        var found = first_of.find(rows_text[i])
        if found:
            provisional[i] = found.value()
        else:
            provisional[i] = len(distinct)
            first_of[rows_text[i]] = len(distinct)
            distinct.append(rows_text[i])
    var ordered = distinct.copy()
    sort(ordered)
    var rank_of = List[Int](length=len(distinct), fill=0)
    for r in range(len(ordered)):  # small-loop(the distinct joined rows, in sorted order)
        rank_of[first_of[ordered[r]]] = r
    var codes_at = Int(out.codes.unsafe_ptr())
    var prov_at = Int(provisional.unsafe_ptr())
    var rank_at = Int(rank_of.unsafe_ptr())
    var tasks = host_predict_task_count_work(n, n)
    var chunk = host_predict_chunk(n, tasks)

    def code_rows(t: Int) {imm codes_at, imm prov_at, imm rank_at, imm chunk, imm n}:
        var dst = _I32P(unsafe_from_address=codes_at)
        var prov = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=prov_at)
        var rank = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=rank_at)
        var begin = t * chunk
        var end = min(begin + chunk, n)
        for i in range(begin, end):
            dst[unsafe_offset=i] = Int32(rank[unsafe_offset=prov[unsafe_offset=i]])

    host_parallelize(code_rows, max(tasks, 1))
    _ = len(provisional)  # read through their addresses by the workers above
    _ = len(rank_of)
    out.m = len(ordered)
    return out^


def msel_sides_i32(sides: MselSides, mut train: List[List[Int32]], mut test: List[List[Int32]]):
    """The int64 sides as int32 rows (each row is below n, an int32 row
    count: one exact narrowing each), every split on the host's workers."""
    var splits = sides.splits()
    train = List[List[Int32]](capacity=splits)
    test = List[List[Int32]](capacity=splits)
    for s in range(splits):  # driver-loop: over the splits (their int32 sides)
        train.append(List[Int32](length=len(sides.train[s]), fill=Int32(0)))
        test.append(List[Int32](length=len(sides.test[s]), fill=Int32(0)))
    var src_tr = List[Int](capacity=max(splits, 1))
    var src_te = List[Int](capacity=max(splits, 1))
    var dst_tr = List[Int](capacity=max(splits, 1))
    var dst_te = List[Int](capacity=max(splits, 1))
    var n_tr = List[Int](capacity=max(splits, 1))
    var n_te = List[Int](capacity=max(splits, 1))
    for s in range(splits):  # driver-loop: over the splits (the narrowing's addresses)
        src_tr.append(Int(sides.train[s].unsafe_ptr()))
        src_te.append(Int(sides.test[s].unsafe_ptr()))
        dst_tr.append(Int(train[s].unsafe_ptr()))
        dst_te.append(Int(test[s].unsafe_ptr()))
        n_tr.append(len(sides.train[s]))
        n_te.append(len(sides.test[s]))
    var src_tr_at = Int(src_tr.unsafe_ptr())
    var src_te_at = Int(src_te.unsafe_ptr())
    var dst_tr_at = Int(dst_tr.unsafe_ptr())
    var dst_te_at = Int(dst_te.unsafe_ptr())
    var n_tr_at = Int(n_tr.unsafe_ptr())
    var n_te_at = Int(n_te.unsafe_ptr())

    def narrow(split: Int) {imm src_tr_at, imm src_te_at, imm dst_tr_at, imm dst_te_at, imm n_tr_at, imm n_te_at}:
        var st = _I64P(unsafe_from_address=MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=src_tr_at)[unsafe_offset=split])
        var se = _I64P(unsafe_from_address=MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=src_te_at)[unsafe_offset=split])
        var dt = _I32P(unsafe_from_address=MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=dst_tr_at)[unsafe_offset=split])
        var de = _I32P(unsafe_from_address=MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=dst_te_at)[unsafe_offset=split])
        var count_tr = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=n_tr_at)[unsafe_offset=split]
        var count_te = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=n_te_at)[unsafe_offset=split]
        for i in range(count_tr):  # small-loop(one split's train rows)
            dt[unsafe_offset=i] = Int32(st[unsafe_offset=i])
        for i in range(count_te):  # small-loop(one split's test rows)
            de[unsafe_offset=i] = Int32(se[unsafe_offset=i])

    host_parallelize(narrow, splits)
    _ = len(src_tr)  # read through their addresses by the workers above
    _ = len(src_te)
    _ = len(dst_tr)
    _ = len(dst_te)
    _ = len(n_tr)
    _ = len(n_te)


# ------------------------------------------------------------ the spec store
#
# A member whose parameter words are numbers (the x_linear CV members) holds
# its spec by handle: the admission mints it, its capsule
# (bindings/msel_split_spec_pack.mojo) releases it, each FIT copies it under
# the store's lock. Serial by nature: the store's bookkeeping.


#: a released, foreign or made-up spec handle's refusal (the store's `gone` parameter)
comptime _SPEC_GONE = "RuntimeError: mojolearn: a splitter spec handle is not live"

# THE STORE (lane stores-rest, 2026-12-11): core/member_store.mojo, the process this file carried as _SpecSlot /
# _SpecStore / _spec_lock / _spec_address / _spec_slot and the store halves of msel_spec_mint / _copy / _release (same
# lock, same handle words, the same refusal words through `gone`, chunk 64 kept). The spec is the store's state itself;
# FIT's copy is made under the store's lock through `hold`, as before. The too-many refusal now reads "too many live
# splitter spec member states" (the store's one form; was "too many live splitter specs"). V2 / 2: the store became
# MemberStoreTable[MselSplitSpec] (generation / live in the store's cell). V3 / 3 (2026-12-28): MselSplitSpec lost
# `sabotage` (the fault is a patch); name and version move together.
comptime _SPECS = MemberStore[MselSplitSpec, "MojolearnMselSplitSpecStoreV3", 3,"splitter spec", _CHUNK, _INDEX_SPAN, _SPEC_GONE]
comptime _SpecPtr = MutPointer[MselSplitSpec, MutUntrackedOrigin]


def msel_spec_mint(spec: MselSplitSpec) raises -> Int:
    """UNPACK: keep a copy of `spec`; the handle (>= 1) goes into the
    member's words. Released by `msel_spec_release`."""
    return _SPECS.mint(spec.copy())


def msel_spec_copy(handle: Int) raises -> MselSplitSpec:
    """FIT: the spec of `handle`, copied under the store's lock."""
    var held = _SPECS.hold(handle)
    try:
        if held.state == 0:
            raise Error(_SPEC_GONE)
        return _SpecPtr(unsafe_from_address=held.state)[].copy()
    finally:
        held.unlock()


def msel_spec_release(handle: Int):
    """The admission's capsule destructor. Never raises."""
    try:
        _ = _SPECS.release(handle)
    except:
        pass
