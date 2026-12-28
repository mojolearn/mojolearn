# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FITTED COPY A MEMBER BODY CALLS (lane w755a, 2026-12-23; moved unchanged out of core/meta_fitted_copy.mojo, and
`_held_family` / `meta_holds_states` out of core/member_meta_archive.mojo): which families' states own other states,
the block-by-block copy of a state that owns none, and `meta_fitted_copy_late`, which reaches the walk of a state that
owns states by the late-bound slot only (why: core/meta_fitted_copy.mojo THE LATE-BOUND WALK).

Why its own module: ensemble/ensemble_member.mojo (the trees library) calls `meta_fitted_copy_late` and nothing else of
that file, whose direct walk imports core/member_meta_archive.mojo and through it the model file's whole reader and
writer (28 core files): every edit of those rebuilt the trees library for code it never calls. This module imports
neither (tools/tests/test_untangle_demo.py holds it to that).

SECOND BINARY: compiled into each unit that calls it; no state (two plans and two state handles in, member calls out)."""
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, member_call,
    MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_BLOCK_BY_INDEX, MEMBER_IMPORT_DONE,
    MEMBER_BLOCK_COEF, MEMBER_BLOCK_INTERCEPT, MEMBER_BLOCK_FEATURE_IMPORTANCES,
)
from core.member_families import MEMBER_FAMILY_ENSEMBLE, MEMBER_FAMILY_CONFORMAL, MEMBER_FAMILY_EXPLAIN
# lane w49-compile-fix: the walk reached from a member body through the late-bound slot
from core.member_late_entry import member_late_entry
from core.entry_table import EntryRef, entry_ref_call


#: The late-bound slot's key of `meta_walk_copy_v1` (core/member_late_entry.mojo; the keys below zero are entries that
#: are no member family: -1001 core/function_rows_verify_commands.mojo VERIFY_COMMANDS_LATE_KEY, -1002
#: core/meta_iterimp_words.mojo II_RENEW_LATE_KEY).
comptime META_WALK_COPY_LATE_KEY = -1003
#: `meta_walk_copy_v1`'s one operation: addresses (src plan, dst plan), ints (src state, dst state).
comptime META_WALK_COPY_OP = 1


def _held_family(family: Int) -> Bool:
    """A family whose states hold other C states (leftovers2: the conformal classes' estimator copies, the explainers'
    model copy), saved as whole NAMED nodes (their settings, fit and labels): in an estimator value of the holder's
    settings (form: a fitted CHILD NAMED) and in its walk's MEMBER_BLOCK_HELD (block form 2). Two compares."""
    return family == MEMBER_FAMILY_CONFORMAL or family == MEMBER_FAMILY_EXPLAIN


def meta_holds_states(family: Int) -> Bool:
    """A member family whose fitted state OWNS other states (a META's META_BLOCK_NESTED, a held family's
    MEMBER_BLOCK_HELD): a block-by-block import of its walk would hand the SAME handles to a second state, so both
    would free them. Its fitted copy is `meta_walk_copy`. Three compares."""
    return family == MEMBER_FAMILY_ENSEMBLE or _held_family(family)


#: THE HAND-OVER (lane w1027, 2026-12-29; whole-plan item L15): how many kept estimators one unit number spans in a
#: hand-over key (`unit * FITTED_HAND_UNIT + kept`; a form keeps far fewer estimators than this)
comptime FITTED_HAND_UNIT = 1048576
#: the words of a hand-over's report, in order: the fitted estimators the last fit used as they were given; how many of
#: them changed owner from the fit before (nothing copied, nothing read, whatever the state holds on a device stays
#: there); how many were copied from the kept estimator; the fitted blocks those copies read through host words (an
#: estimator that holds estimators counts as one)
comptime FITTED_HAND_GIVEN = 0
comptime FITTED_HAND_TAKEN = 1
comptime FITTED_HAND_COPIED = 2
comptime FITTED_HAND_BLOCKS = 3
comptime FITTED_HAND_WORDS = 4


struct FittedHandOver(Copyable, Movable, Defaultable):
    """THE HAND-OVER of fitted states between two fits of one holder (lane w1027; whole-plan item L15, "a fitted copy
    that stays on the device"). A holder that uses estimators AS THEY WERE FITTED (a Stacking with cv='prefit', a
    SelectFromModel(prefit=True), a TunedThresholdClassifierCV(cv='prefit'), a CalibratedClassifierCV over a
    FrozenEstimator: ensemble/ensemble_member.mojo THE ADOPTED ESTIMATORS) made, at every fit, a new fitted copy of each
    kept estimator for the fit's own units and freed the copies of the fit before: every block exported and imported
    through host words (`_blocks_copy`), and whatever the freed copy had put on a device (a resident model, a snapshot,
    a prepared route) made again by the new copy's first call. A unit of such a fit is never fitted or changed by it, so
    the copy the fit before made IS the copy this fit would make: it changes owner instead.

    OWNERSHIP (AGENTS.md part 6: transfer an owned thing by swapping it with an empty value; a buffer handed over is
    owned by its new holder for as long as any view, pointer or queued launch reads it). A state handle is in exactly
    one place at a time: the holder's unit list, or `states` here (set aside by the holder's release, its place in the
    unit list left 0 so the release frees nothing), or the new fit's unit list (`take` leaves 0 here). The state itself
    is never touched: no member is called, no block is read, so every buffer the state owns, on the host and on a
    device, keeps its one owner, the state. What is left here is freed by the holder, once (`states` nonzero).

    `made_*`: the copies made or taken since the holder's last release, by state handle, with the key they were made
    for (`unit * FITTED_HAND_UNIT + kept`): only those are set aside. The holder forgets them (`released`, after it
    freed what was set aside: `emptied`) whenever its kept estimators change, so a state copied from other estimators
    is never handed on.

    THE RULE the holder keeps (audit w1027a; proved per path beside its `_prefit_copy`): a state is handed on only when
    the fit that held it, and every call of the holder between two fits, asked it and never changed it. A holder with
    a path that fits, warm-starts or partial_fits such a state copies for that path instead.

    SECOND BINARY: a value type with no global state; each holder's slot owns its own."""
    var made_states: List[Int]
    var made_keys: List[Int]
    var states: List[Int]
    var keys: List[Int]
    var plans: List[MemberPlan]
    var report: List[Int32]

    def __init__(out self):
        self.made_states = List[Int]()
        self.made_keys = List[Int]()
        self.states = List[Int]()
        self.keys = List[Int]()
        self.plans = List[MemberPlan]()
        # audit w1027a: no word until a holder that uses fitted estimators begins a fit, or the report is read (was: four
        # words allocated for EVERY state of the meta member, a search's fold units included, and freed with it)
        self.report = List[Int32]()

    def begin(mut self):
        """A fit begins: its report starts at zero (its four words made at the first one). Once per fit of a holder
        that made copies, per change of its kept estimators and per read of the report by a holder that made none."""
        if len(self.report) != FITTED_HAND_WORDS:
            self.report = List[Int32](length=FITTED_HAND_WORDS, fill=Int32(0))
            return
        for i in range(FITTED_HAND_WORDS):  # small-loop(the four report words)
            self.report[i] = Int32(0)

    def copied(mut self, state: Int, key: Int, blocks: Int):
        """`state` is a fitted copy this fit made for `key`, through `blocks` blocks. Once per copy."""
        if len(self.report) != FITTED_HAND_WORDS:
            self.begin()  # (a holder whose first fit comes before any release: its report starts here)
        self.made_states.append(state)
        self.made_keys.append(key)
        self.report[FITTED_HAND_GIVEN] += Int32(1)
        self.report[FITTED_HAND_COPIED] += Int32(1)
        self.report[FITTED_HAND_BLOCKS] += Int32(blocks)

    def key_of(self, state: Int) -> Int:
        """The key the copy `state` was made for, or -1 when this fit made no such copy. A scan of the fit's few
        copies, once per unit the holder releases."""
        for i in range(len(self.made_states)):  # small-loop(the copies of one fit)
            if self.made_states[i] == state:
                return self.made_keys[i]
        return -1

    def set_aside(mut self, state: Int, key: Int, var plan: MemberPlan):
        """The holder's release hands `state` (made for `key`, minted on `plan`, the holder's copy of it) here; the
        holder writes 0 in its place. Once per released unit of such a holder."""
        self.states.append(state)
        self.keys.append(key)
        self.plans.append(plan^)

    def take(mut self, key: Int) -> Int:
        """The state set aside for `key` changes owner to the caller (0: none was): its place here is left empty, so
        it is freed by nobody but its new owner. A scan of the few set aside, once per unit of a refit."""
        for i in range(len(self.states)):  # small-loop(the units set aside by one release)
            if self.keys[i] == key and self.states[i] != 0:
                var taken = self.states[i]
                self.states[i] = 0  # (the swap with the empty value, written out for an Int handle)
                self.made_states.append(taken)
                self.made_keys.append(key)
                self.report[FITTED_HAND_GIVEN] += Int32(1)
                self.report[FITTED_HAND_TAKEN] += Int32(1)
                return taken
        return 0

    def released(mut self):
        """The holder released its units: the copies it made are in `states` or freed, so none is remembered."""
        self.made_states = List[Int]()
        self.made_keys = List[Int]()

    def emptied(mut self):
        """The holder freed every state left here."""
        self.states = List[Int]()
        self.keys = List[Int]()
        self.plans = List[MemberPlan]()


def meta_fitted_copy_late(src: MemberPlan, src_state: Int, dst: MemberPlan, dst_state: Int) raises:
    """`meta_fitted_copy` as a MEMBER BODY calls it (core/meta_fitted_copy.mojo module note; lane w49-compile-fix): a
    state that owns states through `meta_walk_copy_v1` from the late-bound slot (one lock and a scan of the few late
    entries, once per copy of such a state), every other state by `_blocks_copy` directly. The same copy, the same
    owners."""
    _ = meta_fitted_copy_counted(src, src_state, dst, dst_state)


def meta_fitted_copy_counted(src: MemberPlan, src_state: Int, dst: MemberPlan, dst_state: Int) raises -> Int:
    """`meta_fitted_copy_late`, answering how many fitted blocks the copy read through host words (lane w1027: a
    hand-over's report, `FittedHandOver.copied`); a state that owns states is one walk and counts as one. The same
    calls as before: the count is the walk's own."""
    if meta_holds_states(src.family):
        var entry = EntryRef(member_late_entry(META_WALK_COPY_LATE_KEY,
            String("fitted copy of an estimator that holds estimators")), 0)
        var addresses: List[Int] = [Int(Pointer(to=src)), Int(Pointer(to=dst))]
        var ints: List[Int] = [src_state, dst_state]
        _ = entry_ref_call(entry, META_WALK_COPY_OP, addresses, ints, List[Float64]())
        _ = src  # read through its address above
        _ = dst
        return 1
    return _blocks_copy(src, src_state, dst, dst_state)


def _derived(block: Int) -> Bool:
    """A shared PUBLICATION block name a member derives from what it imports (module note of
    ensemble/meta_admit_result.mojo)."""
    return block == MEMBER_BLOCK_COEF or block == MEMBER_BLOCK_INTERCEPT or block == MEMBER_BLOCK_FEATURE_IMPORTANCES


def _blocks_copy(src: MemberPlan, src_state: Int, dst: MemberPlan, dst_state: Int) raises -> Int:
    """The block-by-block copy of a state that owns no states (`meta_fitted_copy`'s body before lane w49-compile-fix,
    unchanged): every block exported by index and imported by its name (COPIED in: flags 0, no MEMBER_REFS_LENT), the
    last with MEMBER_IMPORT_DONE and the fit's class count (`src.classes`, or each output's, `src.class_counts`); a
    derived publication block an IMPORT refuses is passed over (`_derived`)."""
    var probe = MemberCall(src.route, src_state)
    probe.block = 0
    probe.flags = MEMBER_BLOCK_BY_INDEX
    _ = member_call(src.member, MEMBER_OP_EXPORT, probe)
    var count = probe.out_cols
    if count < 1:
        raise Error("RuntimeError: mojolearn core C API: the fitted nested estimator exports no fitted block")
    for i in range(count):  # driver-loop: over the nested state's fitted blocks (once per clone)
        var out = MemberCall(src.route, src_state)
        out.block = i
        out.flags = MEMBER_BLOCK_BY_INDEX
        _ = member_call(src.member, MEMBER_OP_EXPORT, out)
        var view = out.dst
        if view.rows > 1 and (view.stride != view.cols or view.offset != 0):
            raise Error("RuntimeError: mojolearn core C API: block " + String(i) + " of the fitted nested estimator is "
                + "not a dense row-major view (stride " + String(view.stride) + ")")
        var last = i == count - 1
        var into = MemberCall(dst.route, dst_state)
        into.block = out.block  # the block's name, as the walk answers it
        into.flags = MEMBER_IMPORT_DONE if last else 0
        into.classes = src.classes
        # each output's class count of a classifier fitted on several (`MemberPlan.class_counts`; 0: one output, or a
        # member whose blocks say them, a forest's FM_BLOCK_CLASSES_PER_OUTPUT)
        into.class_counts = Int(src.class_counts.unsafe_ptr()) if len(src.class_counts) > 0 else 0
        into.x = MemberMatrix(view.data, view.rows, view.cols, view.dtype)
        try:
            _ = member_call(dst.member, MEMBER_OP_IMPORT, into)
        except error:
            if last or not _derived(out.block):
                raise error^
            # a derived publication block this member's IMPORT does not take (`_derived`): passed over
    return count  # (lane w1027: the blocks this copy read through host words, for a hand-over's report)
