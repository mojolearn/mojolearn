# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The x_prep program transport ABI shared by its publishers and its native
callers (lane calltable-prep-decomp, 2026-11-11).

One `abi("C")` entry per x_prep image (`x_prep/transport_device.mojo`,
`x_prep/transport_host.mojo`, published in `core/prep_entry_table.mojo`)
runs every transport operation below on plain words: the bodies of the
Python entries `x_prep_run`, `x_prep_run_scratch`, `x_prep_run_out`,
`x_prep_run_ranges`, `x_prep_dev_put`, `x_prep_dev_free`,
`x_prep_dev_take_rows` and `x_prep_dev_live` with the same checks and the same typed calls.
The caller (`bindings/x_prep_native_owner.mojo`) owns every buffer until the
synchronous call returns and releases the GIL around it, as the entries did.
"""

comptime XP_TRANSPORT_ABI = "mojolearn.x_prep.transport.v2"

comptime XP_RUN = 0            # a: [arena, prog]                  i: [arena_len, stages]
comptime XP_RUN_SCRATCH = 1    # a: [arena, prog]                  i: [arena_len, scratch_len, stages]
comptime XP_RUN_OUT = 2        # a: [arena, prog, out]             i: [arena_len, scratch_len, out_len, stages]
comptime XP_RUN_RANGES = 3     # a: [arena, prog, out, ins, outs]  i: [arena_len, scratch_len, out_len, stages, nins, nouts]
comptime XP_DEV_PUT = 4        # a: [src]                          i: [n_words]            -> slot id
comptime XP_DEV_FREE = 5       # i: [id]
comptime XP_DEV_TAKE_ROWS = 6  # a: [idx]                          i: [src_id, row_words, n_idx]  -> slot id
comptime XP_DEV_LIVE = 7       # (none)                                                    -> live slot count of the store
# Lane vdf-scope-gp (2026-11-24), an addition: a slot's first n_words words into host memory (the store's
# `read`, after every launch queued before it; waits). A Gaussian process member exports the X_train_ it keeps
# as a fold slot through it. A store that does not ship it refuses the operation as unknown.
comptime XP_DEV_READ = 8       # a: [dst]                          i: [id, n_words]        -> 0
# Lane pyout-w4-L6 (2026-12-04), an addition: MaxAbsScaler's direct fit (x_prep/fastmaxabs.mojo `maxabs_fit_direct`,
# the measured PREP3_MAXABS route; the body of the Python entry `x_prep_maxabs_fit_direct`): max_abs_ then scale_
# (2 d float32 words at out) from the n x d float32 C-order host X at x. Only a GPU x_prep image built with
# PREP3_MAXABS ships it; every other publisher refuses it as unknown.
comptime XP_MAXABS_FIT_DIRECT = 9  # a: [x, out]                  i: [n, d]               -> 2 d
# Lane w29-device-io (2026-12-12), an addition: a fresh slot of n_words unspecified words, no upload (the store's
# `create`): THE DEVICE HAND-OFF's output slot (core/member_device_io.mojo `member_handoff_new`), written by a member's
# entry before any read. The x_prep store's entries ship it; any other store refuses it as unknown.
comptime XP_DEV_CREATE = 10        # (none)                           i: [n_words]            -> slot id
# Lane w29-device-io, an addition: the slot's first n_words words overwritten from host memory (the store's `write`;
# waits): THE FALLBACK of a hand-off slot whose writer finished on the host (core/member_device_io.mojo
# `member_handoff_write`, counted). Same shippers as XP_DEV_CREATE.
comptime XP_DEV_WRITE = 11         # a: [src]                          i: [id, n_words]        -> 0
# Lane w29-device-io, an addition: whether the slot's first n_words float32 words are all finite, tested ON THE DEVICE
# (core/input_device.mojo `device_buffer_all_finite`, one status word home): a deferred finite test of a hand-off X
# (core/member_device_io.mojo `member_handoff_enter`). Same shippers as XP_DEV_CREATE.
comptime XP_DEV_FINITE = 12        # (none)                           i: [id, n_words]        -> 1 finite / 0 not
# Lane w29-device-io, an addition: columns of one slot into a column range of another (the store's `columns`: a
# union's column gather and side-by-side placement on the device, times a float32 weight when `scale`; the weight's
# float32 bits travel as an integer word, the ABI carries no floats). Same shippers as XP_DEV_CREATE.
comptime XP_DEV_COLUMNS = 13       # a: [cols int32]                  i: [src_id, n, d, k, dst_id, total, offset, scale, weight_bits] -> 0
# Lane w830 (2026-12-24), additions: the array work of permutation_importance and partial_dependence on the device
# (x_prep/inspection_device.mojo; model_selection/inspection_run.mojo asks). Same shippers as XP_DEV_CREATE.
#: a slot of repeats x m int32 row numbers, each repeat a shuffle of the one before (stream + r of the seed)
comptime XP_DEV_SHUFFLES = 14      # (none)                           i: [dst_id, m, repeats, seed, stream] -> 0
#: `count` copies of a slot's m x d rows, k columns of each replaced: words[b k + j] is a value's float32 bits, or with
#: table_id >= 0 the repeat whose row numbers pick X's own values
comptime XP_DEV_REPLACED = 15      # a: [cols int32, words uint32]    i: [src_id, m, d, dst_id, k, count, table_id] -> 0
#: the average over each block's n rows of `outs` columns of an answer, then the weights' sum (float64)
comptime XP_DEV_AVERAGES = 16      # a: [values f64, weights f32 / 0, dst f64]  i: [n, cols, take, outs, count] -> 0
#: fitted trees walked at grid points: a: [offsets, column, threshold, left, share, mean, below, features, grid, dst]
comptime XP_DEV_TREE_WALK = 17     # i: [trees, nodes, width, nf, points, cap, divisor_bits] -> 0
#: a slot of 2 n words: one column of a slot ascending (missing values last), then its distinct values; info: how many
#: are distinct, how many are numbers
comptime XP_DEV_SORTED = 18        # a: [info int32 x 2]              i: [src_id, n, d, col]   -> slot id
#: words [first, first + n_words) and, with other >= 0, [other, other + n_words) behind them, at one wait
comptime XP_DEV_READ_PART = 19     # a: [dst]                         i: [id, first, n_words, other]  -> 0
#: (lane w833) a fresh slot of a family store that is not the x_prep store (sequence/seq_member_store.mojo) holding the first
#: n_words words of the x_prep store's slot, copied device to device: a hand-off X of that family's members
comptime XP_DEV_ADOPT = 20         # (none)                           i: [x_prep_id, n_words]  -> slot id
#: (lane w833) a fresh slot: a slot's n x d float32 rows with the categorical columns of a fitted category map (map_words
#: uint64 words, core/category_map.mojo's stored form) as their codes (x_prep/category_codes_device.mojo). Same shippers
#: as XP_DEV_CREATE.
comptime XP_DEV_CATEGORY_CODES = 21  # a: [map uint64]                 i: [src_id, n, d, map_words] -> slot id
#: (lane w833; one pass for both since audit w1025a) what the slot's first n_words float32 words hold, the bits of
#: core/input_device.mojo `device_buffer_marks`: 1 a finite word below zero, 2 a NaN or an infinity. Same shippers.
comptime XP_DEV_MARKS = 22         # (none)                           i: [id, n_words]        -> the bits, 0 none
#: (lane w887) a fresh slot holding the n_words float32 words at device address `address` of this library's device, copied
#: device to device: a Session's tensor given to an estimator that reads a hand-off X (core/member_device_io.mojo
#: `MemberLent`). The words are complete (the Session's queue drained); waits. Same shippers.
comptime XP_DEV_LENT = 23          # (none)                           i: [address, n_words]   -> slot id
#: (lane w999) the entries of a slot's n x d float32 rows, the words that are not zero: with columns 0 the n + 1 int32 row
#: starts into `starts`, else the int32 columns and the float32 values into arrays sized by the starts, which are read back
#: from `starts` (x_prep/dense_entries_device.mojo). Same shippers.
comptime XP_DEV_ENTRIES = 24       # a: [starts, columns, values]     i: [id, n, d]           -> the number of entries
#: (lane w1041) slot dst's rows x cols words, column c read from slot src at starts[c] + row * steps[c], or 0 for a
#: negative start (x_prep/placed_device.mojo, which tests the count of the integers): a prediction's class columns in the
#: member's own layout. Same shippers.
comptime XP_DEV_PLACED = 25        # i: [src_id, src_words, rows, cols, dst_id, starts (cols), steps (cols)] -> 0
#: (lane w1041) slot dst's n_words float32 words, the float64 words of slot src (two of its words each) rounded once (the
#: same file). Same shippers.
comptime XP_DEV_NARROWED = 26      # (none)                           i: [src_id, n_words, dst_id] -> 0
#: (audit w1073a) a fresh slot: the rows of slot src (n x d words) whose int32 code in slot codes is `code`, in their order;
#: their count into `count`; none: -1 (x_prep/class_rows_device.mojo). Same shippers.
comptime XP_DEV_CLASS_ROWS = 27    # a: [count int32]                 i: [src_id, n, d, codes_id, code] -> slot id, or -1
#: (audit w1095a) rows of a CSR matrix whose int32 row starts, int32 columns and float32 values are three slots: the rows
#: `numbers` names, in their order, repeats allowed, each row's entries in stored order, as three fresh slots whose ids go
#: into `made` (x_prep/csr_rows_device.mojo). Same shippers.
comptime XP_DEV_CSR_ROWS = 28      # a: [numbers int32, made int64 x 3]  i: [starts_id, columns_id, values_id, n, count] -> entries
#: (lane w1090) a fit's y in a slot (n four-byte words, int32 with `integer`, else float32) coded on the device
#: (x_prep/label_codes_device.mojo): a fresh slot of n int32 class codes, the ranks of the labels among the distinct ones;
#: into `said` (two int64 words) how many are distinct and the slot of their 64-bit words, ascending (two of its words
#: each). A label that is no class (a NaN, an infinity, a fraction): -1, no slot, `said` untouched. Same shippers.
comptime XP_DEV_LABEL_CODES = 29  # a: [said int64]                  i: [src_id, n, integer] -> slot id, or -1
#: (lane w1090) a fresh slot: the n int32 words of slot src as float32, each rounded once (the same file). Same shippers.
#: (lane w1150) a third integer, 1: the slot is of float64 words, every int32 exactly.
comptime XP_DEV_INTS_F32 = 30     # (none)                           i: [src_id, n(, wide)]  -> slot id
#: (lane w1090) a fresh slot: the stored entries of a sparse n x n graph whose three parts lie at DEVICE addresses (float32
#: values, int32 indices, int32 pointers or COO rows; layout 1 CSR, 2 CSC, 3 COO), as float32 rows, columns and values, one
#: block after another (x_prep/edge_triples_device.mojo). Parts that are no such graph: -1, no slot. Same shippers.
comptime XP_DEV_EDGES = 31        # i: [values, indices, pointers, layout, n, stored] -> slot id, or -1
#: (lane w1090c) what the n float32 words of a slot hold as a fit's SAMPLE WEIGHTS, in one pass (x_prep/fit_words_device.mojo):
#: 1 a NaN or an infinity, 2 a word below zero, 4 a word above zero (core/admitted_weights.mojo `admitted_weight_status`'s
#: three flags). Same shippers as XP_DEV_CREATE.
comptime XP_DEV_WEIGHT_MARKS = 32 # (none)                           i: [id, n]              -> the bits
#: (lane w1090c) how many of the n int32 class codes of a slot each of the k codes from `first` on has (0: the classes; -1:
#: the rows of no class too, in the first word), into `counts` (the same file); a code outside them: -1, and `counts` is not
#: written. Same shippers.
#: (lane w1150) a second address and a fifth integer: the n codes are sequences of `steps` steps each, and only the first
#: lengths[s] steps of sequence s are counted.
comptime XP_DEV_CLASS_COUNTS = 33 # a: [counts int32 x k(, lengths)] i: [codes_id, n, k, first(, steps)] -> 0, or -1
#: (lane w1090c) a fresh slot of n float32 ROW WEIGHTS: row i's class weight table[code i] times its sample weight (the
#: words of slot weights_id; -1: none, every row 1), ONE float32 product a row (core/member_class_weight.mojo
#: `member_cw_rows`' statement). Same shippers.
comptime XP_DEV_CLASS_WEIGHT_ROWS = 34 # a: [table float32 x k]      i: [codes_id, n, k, weights_id] -> slot id
#: (lane w1090c) a fresh slot of `total` words laid out from `parts` parts, one behind another, each three integers
#: (kind, source, words): kind 0 the first `words` words of slot `source`; 1 the host words at the address `source`; 2 the
#: int32 words of slot `source` as float32, each rounded once; 3 zeros (`source` unread). The one block a fit's entry reads
#: as [targets | weights | ...] when some of it lies in slots (the same file). Same shippers.
comptime XP_DEV_BLOCK = 35        # i: [total, parts, then (kind, source, words) a part] -> slot id
comptime BLOCK_PART_SLOT = 0
comptime BLOCK_PART_HOST = 1
comptime BLOCK_PART_INTS = 2
comptime BLOCK_PART_ZEROS = 3
#: (lane w1090i) a fresh slot: the n int32 words table[code + 1] of the int32 class codes of a slot, each -1 (a row of no
#: class) or 0 .. k-1, read and written as integers (the same file); a code outside them: -1, no slot. Same shippers.
comptime XP_DEV_CODES_MAPPED = 36 # a: [table int32 x (k + 1)]       i: [codes_id, n, k]     -> slot id, or -1
#: (lane w1108) one CSR of `parts` blocks of n rows side by side, a union's sparse answer (x_prep/csr_join_device.mojo), as
#: three fresh slots whose ids go into `made`. A part's seven integers: its kind, three slots, its columns, its entries and
#: the bits of the float32 its values are multiplied by. CSR_JOIN_ROWS: a CSR's int32 row starts, int32 columns and float32
#: values; CSR_JOIN_DENSE: the first slot's n x cols float32 rows, whose words that are not zero are its entries (the other
#: two slots and the entries unread). Same shippers.
comptime XP_DEV_CSR_JOIN = 37      # a: [made int64 x 3]              i: [n, parts, then seven integers a part] -> entries
comptime CSR_JOIN_PART_WORDS = 7
comptime CSR_JOIN_ROWS = 0
comptime CSR_JOIN_DENSE = 1
#: (audit w1107a) whether any of a slot's first n_words float32 words is an infinity (core/input_device.mojo
#: `device_buffer_any_infinite`): asked of an X already found not finite, to tell a NaN, a missing value, from an infinity.
#: Same shippers.
comptime XP_DEV_INFINITE = 38     # (none)                           i: [id, n_words]        -> 1 an infinity / 0 none
#: (lane w1132) AN ANSWER THAT STAYS ON THE DEVICE: a slot over n_words fresh four-byte words that a RESULT's device field will
#: own (core/device_result.mojo), into `made` their device address, their owner, its free word and DLPack's device type. The
#: slot stands over the words themselves, so what a member writes into it is the answer. Ended by XP_DEV_ANSWERED alone,
#: never by XP_DEV_FREE. Same shippers.
comptime XP_DEV_ANSWER = 39       # a: [made int64 x 4]              i: [n_words]            -> slot id
#: (lane w1132) the end of such a slot. With `owner` 0 the answer is complete: the NaN words of its `count` elements of member
#: dtype `dtype` are published where they lie (an integer's words are left as they are), the queue is drained and the slot
#: given back, the words untouched. With the owner the call failed: the queue is drained, the slot given back and the words
#: freed. Same shippers.
comptime XP_DEV_ANSWERED = 40     # (none)                           i: [id, address, count, owner, dtype] -> 0
#: (lane w1132b) A PREDICTION'S LABELS on the device (x_prep/answer_labels_device.mojo): slot dst's n x cols labels of `words`
#: four-byte words each (1 or 2), read from a table of k labels a column as integers. The class codes: `width` 0, the n x cols
#: int32 words of slot src; else (cols 1) the class each of the n rows x width float32 words of slot src names, as a
#: classifier's predict reads its scores (core/largest_code.mojo). A code outside 0 .. k-1: -1. k 0, no table: the int32 words
#: themselves, widened to int64 for `words` 2. Same shippers.
comptime XP_DEV_LABELS = 41       # a: [table int32 x cols k words]  i: [src_id, n, cols, width, k, words, dst_id] -> 0, or -1
#: (lane w1132b) slot dst's n_words float64 words (two of its words each), the float32 words of slot src widened exactly
#: (x_prep/placed_device.mojo `widened_device`): the public float64 answer of a member that computes it in float32. Same
#: shippers.
comptime XP_DEV_WIDENED = 42      # (none)                           i: [src_id, n_words, dst_id] -> 0
#: (lane w1132c) THE WEIGHTED SUM OF SEVERAL MEMBERS' ANSWERS in slots (x_prep/slot_votes_device.mojo): float64 cells n x k,
#: member after member, divided once where asked, left in slot dst in the form SLOT_VOTE_*. Three integers a member: its slot,
#: its columns (0: the slot holds its int32 class codes) and how many classes it knows. -1: a code of no class. Same shippers.
comptime XP_DEV_VOTED = 43        # a: [weights f64 x (m + 1), places int32 x m k]  i: [n, k, dst_id, form, divides, m, ..] -> 0, or -1
comptime SLOT_VOTE_HEAD = 6
comptime SLOT_VOTE_MEMBER = 3
comptime SLOT_VOTE_WIDE = 0       # float64 cells, two words each
comptime SLOT_VOTE_ROUNDED = 1    # float32 cells
comptime SLOT_VOTE_LARGEST = 2    # one int32 word a row: its first largest cell
#: (lane w1132c) A SLOT OF FLOAT64 WORDS, n_values of them, two of its words each, low word first (core/fold_x_word.mojo
#: `fold_x_wide_word`; XP_DEV_LENT and XP_DEV_ANSWER make one from 2 n_values words): whether every one is finite
#: (x_prep/wide_slot_device.mojo). Same shippers.
comptime XP_DEV_FINITE_WIDE = 44  # (none)                           i: [id, n_values]       -> 1 / 0
#: (lane w1132c) whether an element of a column in a slot (`wide`: of float64 words) is below its float64 word at the host
#: address, or below 0 where that is 0; not `strict`: or equal to it (the same file). Same shippers.
comptime XP_DEV_BELOW = 45        # a: [values f64 x n, or 0]        i: [id, n, wide, strict] -> 1 / 0
#: (lane w1150) a fresh slot: the n four-byte labels of slot src, sequences of `steps` steps, each step from its sequence's
#: length on (float32 whole numbers, one a sequence, at the host address) as the sequence's first
#: (x_prep/fit_words_device.mojo `steps_filled_device`). Same shippers.
#: (lane w1183) The lengths' address, here and of XP_DEV_CLASS_COUNTS, may be THE FOLD X WORD of a slot that holds them
#: (core/fold_x_word.mojo), below 0. And two values of src_id that name no slot, for what is asked of the lengths alone:
#: STEPS_OF_MARKS a fresh slot of n float32 words, 1 at a valid step and 0 at a padded one; STEPS_OF_CHECK 1 when a length is
#: no whole number from 1 to `steps`, else 0.
comptime XP_DEV_STEPS_FILLED = 46 # a: [lengths float32 x n / steps] i: [src_id, n, steps]   -> slot id
comptime STEPS_OF_MARKS = -1
comptime STEPS_OF_CHECK = -2
comptime XP_OP_COUNT = 47


def xp_schema(op: Int) raises -> Tuple[Int, Int]:
    """(addresses, integers) each operation takes, exactly."""
    if op == XP_RUN:
        return (2, 2)
    if op == XP_RUN_SCRATCH:
        return (2, 3)
    if op == XP_RUN_OUT:
        return (3, 4)
    if op == XP_RUN_RANGES:
        return (5, 6)
    if op == XP_DEV_PUT:
        return (1, 1)
    if op == XP_DEV_FREE:
        return (0, 1)
    if op == XP_DEV_TAKE_ROWS:
        return (1, 3)
    if op == XP_DEV_LIVE:
        return (0, 0)
    if op == XP_DEV_READ:
        return (1, 2)
    if op == XP_MAXABS_FIT_DIRECT:
        return (2, 2)
    if op == XP_DEV_CREATE:
        return (0, 1)
    if op == XP_DEV_WRITE:
        return (1, 2)
    if op == XP_DEV_FINITE:
        return (0, 2)
    if op == XP_DEV_COLUMNS:
        return (1, 9)
    if op == XP_DEV_SHUFFLES:
        return (0, 5)
    if op == XP_DEV_REPLACED:
        return (2, 7)
    if op == XP_DEV_AVERAGES:
        return (3, 5)
    if op == XP_DEV_TREE_WALK:
        return (10, 7)
    if op == XP_DEV_SORTED:
        return (1, 4)
    if op == XP_DEV_READ_PART:
        return (1, 4)
    if op == XP_DEV_ADOPT:
        return (0, 2)
    if op == XP_DEV_CATEGORY_CODES:
        return (1, 4)
    if op == XP_DEV_MARKS:
        return (0, 2)
    if op == XP_DEV_LENT:
        return (0, 2)
    if op == XP_DEV_ENTRIES:
        return (3, 3)
    if op == XP_DEV_PLACED:
        return (0, 5)  # and two integers a column (`xp_validate_call`)
    if op == XP_DEV_NARROWED:
        return (0, 3)
    if op == XP_DEV_CLASS_ROWS:
        return (1, 5)
    if op == XP_DEV_CSR_ROWS:
        return (2, 5)
    if op == XP_DEV_LABEL_CODES:
        return (1, 3)
    if op == XP_DEV_INTS_F32:
        return (0, 2)
    if op == XP_DEV_EDGES:
        return (0, 6)
    if op == XP_DEV_WEIGHT_MARKS:
        return (0, 2)
    if op == XP_DEV_CLASS_COUNTS:
        return (1, 4)
    if op == XP_DEV_CODES_MAPPED:
        return (1, 3)
    if op == XP_DEV_CLASS_WEIGHT_ROWS:
        return (1, 4)
    if op == XP_DEV_INFINITE:
        return (0, 2)
    if op == XP_DEV_ANSWER:
        return (1, 1)
    if op == XP_DEV_ANSWERED:
        return (0, 5)
    if op == XP_DEV_LABELS:
        return (1, 7)
    if op == XP_DEV_WIDENED:
        return (0, 3)
    if op == XP_DEV_VOTED:
        return (2, SLOT_VOTE_HEAD)  # and three integers a member (`xp_validate_call`)
    if op == XP_DEV_FINITE_WIDE:
        return (0, 2)
    if op == XP_DEV_BELOW:
        return (1, 4)
    if op == XP_DEV_STEPS_FILLED:
        return (1, 3)
    if op == XP_DEV_BLOCK:
        return (0, 2)  # and three integers a part (`xp_validate_call`)
    if op == XP_DEV_CSR_JOIN:
        return (1, 2)  # and seven integers a part (`xp_validate_call`)
    raise Error("x_prep transport ABI: unknown operation " + String(op))


def xp_validate_call(op: Int, na: Int, ni: Int, nf: Int, result: Int) raises:
    var want = xp_schema(op)
    if ((na != want[0] or ni != want[1] or nf != 0) and not (op == XP_DEV_PLACED and na == 0 and ni > 5 and nf == 0)
            and not (op == XP_DEV_BLOCK and na == 0 and ni >= 5 and (ni - 2) % 3 == 0 and nf == 0)
            and not (op == XP_DEV_VOTED and na == 2 and ni > SLOT_VOTE_HEAD and (ni - SLOT_VOTE_HEAD) % SLOT_VOTE_MEMBER == 0
                     and nf == 0)
            and not (op == XP_DEV_CSR_JOIN and na == 1 and ni > 2 and (ni - 2) % CSR_JOIN_PART_WORDS == 0 and nf == 0)
            and not (op == XP_DEV_INTS_F32 and na == 0 and ni == 3 and nf == 0)
            and not (op == XP_DEV_CLASS_COUNTS and na == 2 and ni == 5 and nf == 0)):
        raise Error("x_prep transport ABI: operation " + String(op) + " takes " + String(want[0])
                    + " addresses, " + String(want[1]) + " integers and no floats")
    if result == 0:
        raise Error("x_prep transport ABI: null result address")


def xp_vendor_word(vendor: String) -> Int:
    """The table key's vendor word for an x_prep image's `x_prep_vendor`
    string: 0 cpu, 1 metal, 2 cuda, 3 hip, else -1 (nothing published)."""
    if vendor == "cpu":
        return 0
    if vendor == "metal":
        return 1
    if vendor == "cuda":
        return 2
    if vendor == "hip":
        return 3
    return -1
