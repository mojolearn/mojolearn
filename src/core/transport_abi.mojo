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

FROZEN (lane w1371, 2026-12-31): every library compiles this file, so one line here rebuilds all of them and moves the
product key of every verify row. It holds THE TRANSPORT'S OWN WORDS and nothing else: the schema name, the program
operations, the operations a family store answers (put, free, take rows, live, read, create, adopt) and the first
operations of the x_prep store (write, finite, columns, MaxAbsScaler's direct fit), with their shapes.

A NEW OPERATION IS A LEAF. Its number goes into a file of its own, core/xp_dev_<topic>.mojo (the next free number: one
past the largest of this file and those leaves; tools/tests/test_xp_dev_numbers.py holds them distinct and without a
gap), imported by the callers that ask it and by the store that answers it only; its shape is a row of the answering
store's schema (x_prep/store_transport_schema.mojo `xp_dev_schema`), its body a row of that store's dispatch
(x_prep/store_transport_device.mojo). Nothing here changes for it: not a number, not a row of `xp_schema`, not
XP_OP_COUNT. The operations numbered 14 to 19 and 21 to 47 were moved to such leaves unchanged (xp_dev_inspection,
xp_dev_codes, xp_dev_tests, xp_dev_lent, xp_dev_sparse, xp_dev_placed, xp_dev_fit_words, xp_dev_block, xp_dev_answer,
xp_dev_votes, xp_dev_steps, xp_dev_door).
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
#: (lane w833) a fresh slot of a family store that is not the x_prep store (sequence/seq_member_store.mojo) holding the first
#: n_words words of the x_prep store's slot, copied device to device: a hand-off X of that family's members
comptime XP_DEV_ADOPT = 20         # (none)                           i: [x_prep_id, n_words]  -> slot id
#: THE WORD A STORE AND ITS CALLERS AGREE ON when a store's entry is published and resolved (core/entry_table.mojo
#: `entry_ref_word`; a family store of another schema names it too). FROZEN at 47, what it was when the feature
#: operations became leaves (lane w1371): it is no longer raised when an operation is added, since a store refuses by
#: number what it does not ship, as every addition since XP_DEV_READ says, and every caller of a new operation is built
#: with the store that answers it. It moves only with the form of the call itself (XP_TRANSPORT_ABI's).
comptime XP_OP_COUNT = 47


def xp_schema(op: Int) -> Tuple[Int, Int]:
    """(addresses, integers) each of the transport's own operations takes, exactly; (-1, -1) for any other number: an
    operation of a leaf, whose shape its store states (x_prep/store_transport_schema.mojo), or no operation."""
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
    if op == XP_DEV_ADOPT:
        return (0, 2)
    return (-1, -1)


def xp_takes(op: Int, addresses: Int, integers: Int) -> String:
    """The refusal of a call whose counts are not its operation's (the one text, here and in a store's own schema)."""
    return ("x_prep transport ABI: operation " + String(op) + " takes " + String(addresses)
            + " addresses, " + String(integers) + " integers and no floats")


def xp_validate_call(op: Int, na: Int, ni: Int, nf: Int, result: Int) raises:
    """The counts of a call of one of the transport's own operations, and its result address. A number that is not one
    of them passes to the store's dispatch, which refuses in its own words what it does not ship (every store ends so);
    the x_prep store, which ships the leaves' operations, validates those too (x_prep/store_transport_schema.mojo
    `xp_dev_validate_call`). A call that is right reads what it read before: its row and three compares."""
    var want = xp_schema(op)
    if (na != want[0] or ni != want[1] or nf != 0) and want[0] >= 0:
        raise Error(xp_takes(op, want[0], want[1]))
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
