# SPDX-License-Identifier: Apache-2.0
"""WHAT THE CORE KEEPS FOR A STATE MADE BY NAME (lane SCHEMA-READER, 2026-12-06; docs/plans/SCHEMA_READER_SPEC.md C11,
C19, C21, C22, C25, C30): the schema estimator a state was made from and what its construction packed for later
calls, so the staged fit and every later call of the state read it once instead of rebuilding the table entry:

  index, kind        the schema estimator (core/member_schema_table.mojo) and its kind word: the admission by
                     kind and class name (core/member_host_surface.mojo `member_host_admit`)
  words              the NEW words the construction packed (a family's admission reads a setting from them:
                     the forest criterion of the deviance targets, PCA's whiten and solver words)
  fit_words          the constructor's fit_option words (C21), merged into every fit's option words
  fit_flags          the estimator's fit flag and a union form's (C19)
  call_words         the call-stage params' option words (C22), handed to every non-fit call
  call_refusal       the CALL stage's refusal, checked once after a fit: the state's next non-fit call raises it
  score              the SCORE method's composition (SCHEMA_SCORE_*: C25)
  y_labels           the fit takes y as labels (a transformer's, C32; or by a parameter's spelling, C41)
  pending_*          the methods the C path does not serve yet (spec C27: a method's c_pending): their operation,
                     query (-1 none) and refusal text, raised by a call of that operation and query
(lane AUDIT-READER removed `in_place`: StandardScaler(copy=False) is the caller passing its X as the transform's
dst, an explicit output; the core never writes the caller's const X: capi/mojolearn_core.h mojolearn_member_call.)

ONE process-wide slot (`MojolearnMemberSchemaStatesV2`, core/shared_slot.mojo), as core/member_labels.mojo keeps the
labels: put at construction (`member_host_new_named`), the call refusal set after each fit, dropped at free. A
non-fit call reads `member_schema_state_peek` (a fixed-size answer, no heap copy) and copies the call words or the
refusal text only when the state has them.

Cost: one locked scan of the live named states per public call (the labels store's own cost), no allocation on the
success path of a call; the words are copied once per construction and once per fit. Serial by nature.
"""
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock


struct MemberSchemaRecord(Copyable, Movable):
    var family: Int
    var state: Int
    var index: Int
    var kind: Int
    var words: List[Float64]
    var fit_words: List[Float64]
    var fit_flags: Int
    var call_words: List[Float64]
    var call_refusal: String
    var score: Int
    var y_labels: Bool
    var precomputed: Bool      # the affinity / metric / kernel is 'precomputed' (spec C30's square-X rows)
    var pending_ops: List[Int]
    var pending_queries: List[Int]
    var pending_texts: List[String]
    # lane PASS2-WIRE: [features, outputs, classes] the last fit of the state saw (empty: none, or an import replaced
    # it): the fitted shape of a family whose member has no shape reading of its own (core/member_host_surface.mojo
    # `member_host_shape`)
    var fitted_shape: List[Int]

    def __init__(out self, family: Int, state: Int, index: Int, kind: Int):
        self.family = family
        self.state = state
        self.index = index
        self.kind = kind
        self.words = List[Float64]()
        self.fit_words = List[Float64]()
        self.fit_flags = 0
        self.call_words = List[Float64]()
        self.call_refusal = String("")
        self.score = 0
        self.y_labels = False
        self.precomputed = False
        self.pending_ops = List[Int]()
        self.pending_queries = List[Int]()
        self.pending_texts = List[String]()
        self.fitted_shape = List[Int]()


struct MemberSchemaPeek(Copyable, Movable):
    """A state's record without its lists: `found` False for a state not made by name (then -1 / 0 / False)."""
    var found: Bool
    var index: Int
    var kind: Int
    var score: Int
    var refused: Bool
    var call_words: Int
    var y_labels: Bool
    var pending: Int
    var precomputed: Bool  # the record's `precomputed` (lane PASS2-WIRE: KernelSvm's GPU query rule)

    def __init__(out self):
        self.found = False
        self.index = -1
        self.kind = -1
        self.score = 0
        self.refused = False
        self.call_words = 0
        self.y_labels = False
        self.pending = 0
        self.precomputed = False


struct MemberSchemaStates(Defaultable, Movable):
    var lock: List[Int64]
    var records: List[MemberSchemaRecord]

    def __init__(out self):
        # side-effect free besides building the value (core/shared_slot.mojo, FIRST CREATION)
        self.lock = List[Int64](length=1, fill=Int64(0))
        self.records = List[MemberSchemaRecord]()


# V2 (lane PASS2-WIRE): MemberSchemaRecord gained `fitted_shape`; a new name, so no image built with the V1 record
# layout ever shares this store (the slot's own word cannot see a field added to the records it holds)
comptime MEMBER_SCHEMA_STATES = SharedSlot[MemberSchemaStates, "MojolearnMemberSchemaStatesV2", 2]


def member_schema_state_put(record: MemberSchemaRecord) raises:
    """Keep `record` for its (family, state) (replacing an older one). Once per construction."""
    var slot = MEMBER_SCHEMA_STATES.get_or_create_ptr()
    var held = record.copy()
    var word = rebind[MutPointer[Int64, MutUntrackedOrigin]](slot[].lock.unsafe_ptr())
    shared_slot_lock(word)
    for i in range(len(slot[].records)):  # small-loop(the live named states, once per construction)
        if slot[].records[i].state == record.state and slot[].records[i].family == record.family:
            _ = slot[].records.pop(i)
            break
    slot[].records.append(held^)
    shared_slot_unlock(word)


def member_schema_state_get(family: Int, state: Int) raises -> List[MemberSchemaRecord]:
    """The whole record of `family`'s `state` (a list of one), or an empty list. Once per fit."""
    var found = List[MemberSchemaRecord]()
    var slot = MEMBER_SCHEMA_STATES.get_or_create_ptr()
    var word = rebind[MutPointer[Int64, MutUntrackedOrigin]](slot[].lock.unsafe_ptr())
    shared_slot_lock(word)
    for i in range(len(slot[].records)):  # small-loop(the live named states, once per fit)
        if slot[].records[i].state == state and slot[].records[i].family == family:
            found.append(slot[].records[i].copy())
            break
    shared_slot_unlock(word)
    return found^


def member_schema_state_peek(family: Int, state: Int) raises -> MemberSchemaPeek:
    """The scalar part of `family`'s `state` record (no list copied). Once per public call."""
    var peek = MemberSchemaPeek()
    var slot = MEMBER_SCHEMA_STATES.get_or_create_ptr()
    var word = rebind[MutPointer[Int64, MutUntrackedOrigin]](slot[].lock.unsafe_ptr())
    shared_slot_lock(word)
    for i in range(len(slot[].records)):  # small-loop(the live named states, once per call)
        if slot[].records[i].state == state and slot[].records[i].family == family:
            peek.found = True
            peek.index = slot[].records[i].index
            peek.kind = slot[].records[i].kind
            peek.score = slot[].records[i].score
            peek.refused = slot[].records[i].call_refusal.byte_length() > 0
            peek.call_words = len(slot[].records[i].call_words)
            peek.y_labels = slot[].records[i].y_labels
            peek.pending = len(slot[].records[i].pending_ops)
            peek.precomputed = slot[].records[i].precomputed
            break
    shared_slot_unlock(word)
    return peek^


def member_schema_state_refusal(family: Int, state: Int, text: String) raises:
    """Set (a CALL-stage refusal) or clear ("") the stored refusal of `family`'s `state`. Once per fit / import."""
    var slot = MEMBER_SCHEMA_STATES.get_or_create_ptr()
    var word = rebind[MutPointer[Int64, MutUntrackedOrigin]](slot[].lock.unsafe_ptr())
    shared_slot_lock(word)
    for i in range(len(slot[].records)):  # small-loop(the live named states, once per fit)
        if slot[].records[i].state == state and slot[].records[i].family == family:
            slot[].records[i].call_refusal = text.copy()
            break
    shared_slot_unlock(word)


def member_schema_state_shape_put(family: Int, state: Int, shape: List[Int]) raises:
    """Keep (empty: forget) the fitted shape [features, outputs, classes] of `family`'s `state`. Once per fit / import."""
    var slot = MEMBER_SCHEMA_STATES.get_or_create_ptr()
    var word = rebind[MutPointer[Int64, MutUntrackedOrigin]](slot[].lock.unsafe_ptr())
    shared_slot_lock(word)
    for i in range(len(slot[].records)):  # small-loop(the live named states, once per fit)
        if slot[].records[i].state == state and slot[].records[i].family == family:
            slot[].records[i].fitted_shape = shape.copy()
            break
    shared_slot_unlock(word)


def member_schema_state_shape(family: Int, state: Int) raises -> List[Int]:
    """The fitted shape kept for `family`'s `state` (empty: none). Once per shape read."""
    var found = List[Int]()
    var slot = MEMBER_SCHEMA_STATES.get_or_create_ptr()
    var word = rebind[MutPointer[Int64, MutUntrackedOrigin]](slot[].lock.unsafe_ptr())
    shared_slot_lock(word)
    for i in range(len(slot[].records)):  # small-loop(the live named states, once per shape read)
        if slot[].records[i].state == state and slot[].records[i].family == family:
            found = slot[].records[i].fitted_shape.copy()
            break
    shared_slot_unlock(word)
    return found^


def member_schema_state_drop(family: Int, state: Int):
    """Forget `family`'s `state` (its free). Never raises."""
    try:
        var slot = MEMBER_SCHEMA_STATES.get_or_create_ptr()
        var word = rebind[MutPointer[Int64, MutUntrackedOrigin]](slot[].lock.unsafe_ptr())
        shared_slot_lock(word)
        for i in range(len(slot[].records)):  # small-loop(the live named states, once per free)
            if slot[].records[i].state == state and slot[].records[i].family == family:
                _ = slot[].records.pop(i)
                break
        shared_slot_unlock(word)
    except:
        pass
