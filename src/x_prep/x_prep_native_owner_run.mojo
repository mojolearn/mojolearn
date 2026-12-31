# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""RUN of the x_prep owner (bindings/x_prep_native_owner.mojo): the R3
transport switch read. No Python import (tools/python_free_dirs.sh). Lane
rs-shared-infra-b (2026-11-12): moved word for word. The owner's output-range
merge (`_xprep_merge`) was a copy of `_merge_pairs` kept so the owner did not
import the arena runner; it now calls `_merge_pairs` in the Python-free
bindings/arena_prog_run.mojo."""
from std.memory import unsafe_memcpy
from core.entry_table import EntryRef
from core.prep_entry_table import xp_transport_call
from core.transport_abi import XP_RUN, XP_RUN_SCRATCH, XP_RUN_OUT, XP_RUN_RANGES, XP_DEV_PUT, XP_DEV_FREE, XP_DEV_TAKE_ROWS
from core.arena_prog_run import _merge_pairs
# audit layer-ens (2026-12-10): `xprep_r3` (the R3 switch read) moved word for word to core/env_switches.mojo; its
# importers name it there


# ---------------------------------------------------------------- typed run (lane encprog-typed, 2026-11-12)
# The body of the owner's program run (bindings/x_prep_native_owner_door.mojo
# `xprep_run`, the transport of every x_prep program the stateless, encoder,
# imputer, label and selector owners build) on typed input records. The door
# resolves the Python-held parts once per run (UNPACK: each input's buffer
# address, its resident cache slot, its DeviceRows fields, the selected
# image's route words) and calls `xprep_execute` with the GIL released. The
# input copies, puts, row gathers, range descriptors and the run call are the
# ones `xprep_run` made in the same order per input: no bit moves.

comptime XPREP_F32P = MutPointer[Float32, MutUntrackedOrigin]


@fieldwise_init
struct XprepInput(ImplicitlyCopyable, Movable):
    """One input record of a program: `words` arena words at `offset`, from
    the door's owner record `owner` (a `(kind, value, indices, rows, cols)`
    tuple as `xprep_values` returns it), or, when `owner` is -1, from
    program-owned native words at `address` (a parameter list)."""
    var offset: Int
    var words: Int
    var address: Int
    var owner: Int


# `XprepInput.owner` of a typed RUN's native buffer (x_prep/iterimp_run.mojo:
# a block it holds, or a fitted vector its door keeps alive): copied into the
# arena like a parameter list, or, at 1048576 words or more on a range-runner
# image with the device put and when no stage rewrites it, put on the device
# directly as a caller buffer of that size is.
comptime XPREP_OWNER_NATIVE = -2


@fieldwise_init
struct XprepRunInput(ImplicitlyCopyable, Movable):
    """One input as the door resolved it: `words` arena words at `offset`.
    `address`: the host words (or a DeviceRows base) the door keeps alive.
    `source`: a resident slot the door's cache holds (-1: none). `put`: put
    `put_words` words from `address` into a slot this run owns. `rows`: a
    DeviceRows selection (`n_rows` rows of `cols` words, int64 indices at
    `indices`) taken on the device out of the base slot. `source` -2 or
    less (lane w891): no input but an ANSWER that stays on the device, the
    `words` words at `offset` copied after the run into store slot
    -source - 2."""
    var offset: Int
    var words: Int
    var address: Int
    var source: Int
    var put: Bool
    var put_words: Int
    var rows: Bool
    var indices: Int
    var n_rows: Int
    var cols: Int


def xprep_slot_record(mut inputs: List[XprepRunInput], offset: Int, words: Int, slot: Int):
    """The record of an answer kept in slot `slot` (`XprepRunInput.source` -slot - 2), put in its place by offset: the
    run lists the words between two records as the ones to bring home. ONE BODY (audit w1027a: moved unchanged out
    of x_prep/prep_member.mojo `_slot_record`, which calls it, for the IterativeImputer's runner,
    x_prep/iterimp_native_runner.mojo). After a record of the same offset (an in-out input that a stage rewrites): the
    range then comes home as that record says AND goes into the slot (`xprep_execute`: the in-out pairs, then the
    stays)."""
    var at = len(inputs)
    while at > 0 and inputs[at - 1].offset > offset:  # small-loop(a program's few input records)
        at -= 1
    inputs.insert(at, XprepRunInput(offset, words, 0, -slot - 2, False, 0, False, 0, 0, 0))


@fieldwise_init
struct XprepCaps(ImplicitlyCopyable, Movable):
    """What a run needs to know about the selected x_prep image, resolved
    once per estimator by its device route (bindings/scaler_route_unpack.mojo):
    the transport entry and which optional entries the image exports.
    `held` False: nothing is resolved and the door reads the image's entry
    dictionary by name, as before (`xprep_caps`)."""
    var held: Bool
    var key: EntryRef
    var has_out: Bool
    var has_scratch: Bool
    var has_ranges: Bool
    var dev_put: Bool


@fieldwise_init
struct XprepRoute(ImplicitlyCopyable, Movable):
    """The run's route words, read by the door from the selected image:
    the range runner, device scratch, the `x_prep_run_out` entry."""
    var ranges: Bool
    var device_scratch: Bool
    var has_out: Bool


def xprep_execute(key: EntryRef, arena: Int, host: Int, scratch: Int, output: Int, out_words: Int,
                  program: List[Int32], inputs: List[XprepRunInput], inout_ranges: List[Int], route: XprepRoute,
                  mut owned: List[Int]) raises:
    """`xprep_execute_only` whose every word outside the inputs comes home."""
    xprep_execute_only(key, arena, host, scratch, output, out_words, program, inputs, inout_ranges, route, owned, False,
                       List[Int]())


def xprep_execute_only(key: EntryRef, arena: Int, host: Int, scratch: Int, output: Int, out_words: Int,
                       program: List[Int32], inputs: List[XprepRunInput], inout_ranges: List[Int], route: XprepRoute,
                       mut owned: List[Int], only: Bool, wanted: List[Int]) raises:
    """`only` (lane w1132c), on an image with the range runner: of the arena the [from, to) pairs of `wanted` alone come home,
    and the answers kept in slots go there; no other word crosses, and the host arena holds zeros for it.
    RUN: the inputs into the arena (or onto the device), then one program
    run. Every slot this run acquires is appended to `owned` (the door frees
    them with `xprep_release`). The door keeps every addressed buffer alive
    and has released the GIL."""
    var ins = List[Int32]()
    var outs = List[Int32]()
    var stays = List[Int32]()  # the answers kept in a slot, as output quads (x_prep/arena_io.mojo `copy_out_ranges_to_store`)
    var last = 0
    for k in range(len(inputs)):  # driver-loop: over the program's input records
        var r = inputs[k]
        var offset = r.offset
        var words = r.words
        var source = r.source
        if r.put:
            var put_src: List[Int] = [r.address]
            source = xp_transport_call(key, XP_DEV_PUT, put_src, [r.put_words])
            owned.append(source)
        if r.rows:
            var idx: List[Int] = [r.indices]
            source = xp_transport_call(key, XP_DEV_TAKE_ROWS, idx, [source, r.cols, r.n_rows])
            owned.append(source)
        if source < 0:
            if source <= -2:
                if offset > last:
                    outs.append(Int32(last))
                    outs.append(Int32(offset))
                    outs.append(-1)
                    outs.append(1)
                last = max(last, offset + words)  # (an answer may be a part of an input's own words)
                stays.append(Int32(offset))
                stays.append(Int32(offset + words))
                stays.append(Int32(source))
                stays.append(1)
                continue
            unsafe_memcpy(dest=XPREP_F32P(unsafe_from_address=arena + 4 * offset),
                          src=XPREP_F32P(unsafe_from_address=r.address), count=words)
        if route.ranges:
            if source < 0 and len(ins) >= 3 and ins[len(ins) - 1] < 0 and Int(ins[len(ins) - 2]) == offset:
                ins[len(ins) - 2] = Int32(offset + words)
            else:
                ins.append(Int32(offset))
                ins.append(Int32(offset + words))
                ins.append(Int32(source))
            if offset > last:
                outs.append(Int32(last))
                outs.append(Int32(offset))
                outs.append(-1)
                outs.append(1)
            last = offset + words
    if route.ranges and last < host:
        outs.append(Int32(last))
        outs.append(Int32(host))
        outs.append(-1)
        outs.append(1)
    if route.ranges and only:
        outs = _merge_pairs(wanted.copy())
    elif route.ranges and len(inout_ranges) > 0:
        # the in-out input ranges come back too
        var pairs = List[Int]()
        for i in range(len(outs) // 4):  # driver-loop: over the program's output ranges
            pairs.append(Int(outs[4 * i]))
            pairs.append(Int(outs[4 * i + 1]))
        for j in range(len(inout_ranges)):  # driver-loop: over the program's in-out input ranges
            pairs.append(inout_ranges[j])
        outs = _merge_pairs(pairs^)
    for i in range(len(stays)):  # small-loop(four words an answer that stays; none in an ordinary run)
        outs.append(stays[i])
    var nst = len(program) // 16
    var pa = Int(program.unsafe_ptr())
    var sc = scratch if route.device_scratch else 0
    if route.ranges:
        var addresses: List[Int] = [arena, pa, output, Int(ins.unsafe_ptr()), Int(outs.unsafe_ptr())]
        _ = xp_transport_call(key, XP_RUN_RANGES, addresses, [host, sc, out_words, nst, len(ins) // 3, len(outs) // 4])
    elif out_words > 0 or (route.device_scratch and route.has_out):
        var addresses: List[Int] = [arena, pa, output]
        _ = xp_transport_call(key, XP_RUN_OUT, addresses, [host, sc, out_words, nst])
    elif route.device_scratch:
        var addresses: List[Int] = [arena, pa]
        _ = xp_transport_call(key, XP_RUN_SCRATCH, addresses, [host, scratch, nst])
    else:
        var addresses: List[Int] = [arena, pa]
        _ = xp_transport_call(key, XP_RUN, addresses, [host + scratch, nst])
    # The address words above are not owners: keep both descriptor lists
    # live until the native call returns.
    _ = ins^
    _ = outs^


def xprep_release(key: EntryRef, owned: List[Int]) -> String:
    """Free every slot one run acquired, newest first, even when one fails;
    the failures as text (empty on success)."""
    var failures = String()
    for i in range(len(owned)):  # driver-loop: attempt every gather/direct release even when an earlier free raises
        var slot = owned[len(owned) - 1 - i]
        try:
            _ = xp_transport_call(key, XP_DEV_FREE, List[Int](), [slot])
        except error:
            failures += ("" if failures.byte_length() == 0 else "; ") + "slot " + String(slot) + ": " + String(error)
    return failures
