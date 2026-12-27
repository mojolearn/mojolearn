# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE MINT, THE FREE AND THE STATE OUTPUTS OF A TABLE STATE (2026-12-27; moved out of core/member_state_ops.mojo;
AGENTS.md part 5 "Compilation and verification are untangled").

WHY its own module. Three libraries compiled core/member_state_ops.mojo (2,695 lines) for one or two of its functions:
the neural runtime's and the formats' for `member_state_output_mint` (a model import's and a file reader's state
output), the causal language model's for `member_state_outputs` and `member_state_free`. With that file came the
notice renderer, the model file's reader and writer (core/member_meta_archive.mojo), the archive entry and the ONNX
import. This module holds what those callers run and imports none of them.

THE ONE TIE TO THE MODEL FILE was the address of `meta_walk_copy_v1` (core/meta_fitted_copy.mojo), which the mint of a
state that holds states publishes into the late-bound slot (core/meta_fitted_copy_late.mojo). It is a PARAMETER here:

  member_state_mint_from(made, publish, walk)          the mint's body, with the walk's entry handed in
  member_state_mint_words_from(made, publish, walk)    the mint of a state made from words
  member_state_output_mint_from(..., publish, walk)    THE ONE MINT OF A "STATE" OUTPUT
  member_state_outputs_from(..., publish, walk)        THE STATE OUTPUTS of a call

core/member_state_ops.mojo's `member_state_mint_made`, `member_state_mint_words`, `member_state_output_mint` and
`member_state_outputs` are these with `publish` True and the walk's entry (inlined: no call is added), so every caller
of those names runs what it ran. A library that does not hold the walk calls the `_plain` forms (`publish` False): the
same body, and a state that holds states is refused in words there, never minted without its walk published. The
states those libraries make as outputs hold none (a session, a block, a tokenizer, a table of a file).

MOVED UNCHANGED: `member_state_free`, `member_state_schema_of`, `member_state_kept_handles`, `_output_values`,
`_seed_want`, `_seed_keep`. core/member_state_ops.mojo imports them back, so its importers still find them there.

COST, per function a caller can repeat: the mint and the free run once per state, the output mint once per state a
method answers, the outputs once per call of a method that makes a state; each pays what its body paid in
core/member_state_ops.mojo. The parameter adds one Bool test, and only for a state that holds states (the three
compares that guard the publication are the old ones). No lookup, copy, allocation or lock is added.

SECOND BINARY: compiled into each library that mints or frees a state; no state of its own (the state table and the
late-bound slot are process-wide named slots)."""
from core.gp_kernel_states import gp_kernel_params_named, gp_kernel_state_free
from core.member_abi import MemberCall, MemberPlan, member_call, MEMBER_OP_FREE, MEMBER_OP_EXPORT, MEMBER_I64
from core.member_families import MEMBER_FAMILY_GP, MEMBER_FAMILY_LM_TOKENIZER
from core.member_host_make import MemberNamed, member_host_adopt
from core.member_host_params import member_host_pending_drop, member_host_estimator_value
from core.member_late_entry import member_late_publish
from core.member_route_resolve import member_route
from core.member_route_rule import MEMBER_ROUTE_MODE_DEFAULT
from core.member_schema_cache import schema_estimator_ref, schema_kind_ref
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_types import (
    SchemaValue, SchemaParam, SchemaMethod, SCHEMA_FITTED_KEEP, SCHEMA_VALUE_ESTIMATOR, SCHEMA_VALUE_ESTIMATOR_LIST,
    SCHEMA_OUT_STATE, SCHEMA_HOLDS_SELF, SCHEMA_ESTIMATOR_SPEC,
)
from core.member_state_drop import member_state_drop, member_state_unmade
from core.member_state_table import (
    MemberStatePtr, member_state_mint, member_state_at, member_state_defer_free, member_state_find, member_state_keep,
    member_state_hold_more, member_state_streams_seen,
)
from core.meta_children import meta_children_orphaned, meta_children_adopt, meta_children_free
from core.meta_fitted_copy_late import META_WALK_COPY_LATE_KEY, meta_holds_states
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.result_store import ResultArray
from core.seam_lm_tok import seam_tok_state_mint
from core.seam_meta import seam_meta_admit_release
from core.seam_meta_state import seam_par_twin_release_handle
from core.seed_stream import seed_handles


def _walk_absent_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The entry the `_plain` forms hand in where a library holds no walk. It is never published (`publish` is False
    with it) and so never called; it answers a refusal code."""
    return 1


def _seed_want(entry: MemberStatePtr, mut want: List[Int]):
    """The streams the state's seed parameters name (and those of a replacement WAITING on it, which takes its place at
    the next fit) appended to `want`, and the record's `seeds` word set (core/seed_stream.mojo `seed_handles`). Never
    raises. Once per mint, set_params and waiting replacement; one load and compare while no stream was ever given (the
    word stays 0)."""
    if not member_state_streams_seen():
        return
    entry[].record.seeds = seed_handles(entry[].record, want)
    if entry[].record.pending != 0:
        try:
            var waiting = member_state_find(entry[].record.pending)
            waiting[].record.seeds = seed_handles(waiting[].record, want)
            entry[].record.seeds |= waiting[].record.seeds  # (the next fit runs with the waiting values)
        except:
            pass


def _seed_keep(entry: MemberStatePtr):
    """`_seed_want`, each stream held beside what the state holds (nothing for a state given none)."""
    var want = List[Int]()
    _seed_want(entry, want)
    member_state_hold_more(entry, want)


def member_state_mint_from(var made: MemberNamed, publish: Bool, walk: NativeDescriptorCall) raises -> Int:
    """A state the core made into the state table: its handle. The table's refusal (full) frees the member state (and
    a META's plan store entry) first. Once per state (was capi/mojolearn_core_capi.mojo `_mint`).
    A composite's mint publishes the walk's late-bound entry `walk` (core/meta_fitted_copy.mojo) when `publish`; a
    caller that holds no walk (`publish` False) is refused a composite in words, and the made state is freed."""
    var record = MemberSchemaRecord()
    swap(record, made.record)
    # lane w60a-live-state: the nested states a LOAD kept for this state (a meta-estimator that renews its search per
    # fit: core/member_meta_archive.mojo `_construct`), held by it once minted (freed with it), or freed with it on the
    # table's refusal. One length compare for any state that is not a meta-estimator; once per mint
    var children = meta_children_orphaned(record)
    var handle = 0
    try:
        # lane w49-compile-fix (applied by w49-native, wave49-core-causes.md entry 1): a state that owns or names nested
        # states publishes the walk's late-bound entry first (a member body copies such a state through it:
        # core/meta_fitted_copy.mojo `meta_fitted_copy_late`); three compares and one len for any other mint
        if meta_holds_states(made.plan.family) or len(record.nested_index) > 0:
            if not publish:
                raise Error("RuntimeError: mojolearn core: an estimator that holds estimators is made through the "
                    + "library's construction, which publishes its fitted copy; this state output cannot make one")
            member_late_publish(META_WALK_COPY_LATE_KEY, walk)
        handle = member_state_mint(made.plan.copy(), made.state, record^)
    except error:
        member_state_unmade(made.plan, made.state)
        meta_children_free(children)
        raise error^
    meta_children_adopt(handle, children)
    if member_state_streams_seen():
        _seed_keep(member_state_find(handle))  # (a stream given as a seed: held; one kind compare per value otherwise)
    return handle


def member_state_mint_words_from(var made: MemberNamed, publish: Bool, walk: NativeDescriptorCall) raises -> Int:
    """The mint of a state MADE FROM WORDS, with no named values: a handle-valued attribute's (kernel_, a
    CompoundKernel's kernels) and a "state" output's (clone_with_theta). `member_state_mint_from`; then a Gaussian
    process kernel gets the parameters its words hold (core/gp_kernel_states.mojo `gp_kernel_params_named`), so its
    get_params, repr, clone and digest are those of the kernel it is (lane w773: they were the class's defaults, and a
    Sum or a power, which has no default operand, had no digest). A refusal frees the state. Once per such state; two
    compares for any other."""
    var named = made.plan.family == MEMBER_FAMILY_GP and made.record.role == SCHEMA_ESTIMATOR_SPEC
    var handle = member_state_mint_from(made^, publish, walk)
    if not named:
        return handle
    try:
        gp_kernel_params_named(handle)
    except error:
        gp_kernel_state_free(handle)
        raise error^
    return handle


def member_state_free(family: Int, state: Int) raises:
    """THE ONE FREE of a live table handle (mojolearn_member_free; a refusal part-way through a call that made states;
    the core verify's lane end). Was capi/mojolearn_core_capi.mojo `_free`, unchanged."""
    var entry = member_state_at(family, state)
    # ABI 9 (docs/plans/C_LIBRARY_NN_SURFACE.md 3.3): a state another state holds (a decode session's block) is
    # not freed under its holder: its handle is refused from now on and the last holder's free frees it. A state
    # nobody holds pays one compare (read without the lock: a hold racing this free is the caller's misuse)
    if entry[].holders > 0 and member_state_defer_free(state):
        return
    # lane core-params W6 (applied by lane wire5-core, row 16): a replacement waiting for the next fit goes with the
    # state; one compare when none waits
    if entry[].record.pending != 0:
        member_host_pending_drop(entry[].record)
    var made = entry[].state
    var call = MemberCall(entry[].plan.route, made)
    _ = member_call(entry[].plan.member, MEMBER_OP_FREE, call)
    # a META state's plan store entry (with the nested clones it owns) goes after its FREE (lane E0's wiring W-2):
    # one compare for every other family
    seam_meta_admit_release(entry[].plan)
    member_state_drop(state)  # the handle, its plan and its record, and the states it owns, whole (lane w773)
    # audit-par (lane p1b2's doubt): a parallel driver's cached device copies of this state go now, on their devices
    # (was: kept until the next parallel call's sweep, holding device memory). One lock and a short scan per free
    seam_par_twin_release_handle(state)


def member_state_schema_of(family: Int, kind: Int) raises -> Int:
    """The schema estimator of `family` and `kind` that is not a named constructor (C56), -1 none: what a function's
    "state" output makes when the generator gave no index. A scan of the schema table, once per such state output."""
    # audit w622a: the scan under ONE section lookup (core/member_schema_cache.mojo `schema_kind_ref`): the old loop read
    # the generated digits at no lookup and took one `schema_estimator_ref` per matching estimator; lane w622 added a
    # directory lookup before it. Now one lookup in all, none in the loop
    var found = -1
    _ = schema_kind_ref(family, kind, True, found)
    return found


def member_state_output_mint_from(family: Int, kind: Int, member_handle: Int, index: Int, plan: MemberPlan,
                                  holds: List[Int], publish: Bool, walk: NativeDescriptorCall) raises -> Int:
    """THE ONE MINT OF A "STATE" OUTPUT (C55; interface version 13, lane wire-core, docs/plans/WIRE_WAVE1_CONTRACT.md
    A3.5): a state a member made (`member_handle` of `kind`, answered in `call.out_state` / `_kind` or in a state
    output's export block) becomes a C state of this library. LM_TOKENIZER's members adopt through their own
    construction by name (tokenizer/corpus_entry.mojo `tok_state_mint`: the pending slot's token); every other family's
    state is adopted as it is (core/member_host_make.mojo `member_host_adopt`: the record a construction by name with
    no values builds, `plan` the calling state's plan or the family's route, its kind set). `index` the schema
    estimator it is (-1: found by family and kind). Then the new state HOLDS each handle of `holds` (the calling state,
    a C53 "keep" param's state), let go at its own free. A refusal frees what was made. Once per state output.
    `publish`, `walk`: `member_state_mint_from`'s."""
    var handle: Int
    if family == MEMBER_FAMILY_LM_TOKENIZER:
        handle = seam_tok_state_mint(kind, member_handle)
    else:
        var at = index if index >= 0 else member_state_schema_of(family, kind)
        if at < 0:
            var free = MemberCall(plan.route, member_handle)
            try:
                _ = member_call(plan.member, MEMBER_OP_FREE, free)
            except:
                pass
            raise Error("RuntimeError: mojolearn core: a state output of family " + String(family) + " and kind "
                + String(kind) + " names no estimator of this library's schema")
        var made = member_host_adopt(at, plan.copy(), member_handle)
        handle = member_state_mint_words_from(made^, publish, walk)
    try:
        for k in range(len(holds)):  # small-loop(the states one new state holds: one to three)
            if holds[k] > 0:
                member_state_keep(handle, holds[k])
    except error:
        try:
            member_state_free(family, handle)
        except:
            pass
        raise error^
    return handle


def member_state_output_mint_plain(family: Int, kind: Int, member_handle: Int, index: Int, plan: MemberPlan,
                                   holds: List[Int]) raises -> Int:
    """`member_state_output_mint_from` for a library that holds no walk of a state that holds states (module note): the
    same mint; a state output that holds states is refused in words. Once per state output."""
    return member_state_output_mint_from(family, kind, member_handle, index, plan, holds, False, _walk_absent_v1)


def _output_values(handle: Int, holds: List[Int], keys: List[String], values: List[SchemaValue]):
    """The named values of a state a method answered that HOLDS others (lane w776): a decode session of
    `block.decode_session(state)` has its block and its state, a CausalLMState of `model.allocate_state(batch_size,
    max_tokens)` its owner and the two sizes, as the same objects made by their constructors have them. The class's "keep"
    params take the held states in order (the schema's "holds" names the calling state first, as the constructors do), its
    other params the method's values of their names. Its get_params answered the class's defaults, and its saved state had
    nothing to be made from. Nothing for a class with no "keep" param. Once per such state output: one scan of its
    params. Never raises."""
    try:
        var entry = member_state_find(handle)
        if not entry[].record.named():
            return
        ref e = schema_estimator_ref(entry[].record.index)[]
        var at = 0
        var made_keys = List[String]()
        var made_values = List[SchemaValue]()
        for j in range(len(e.params)):  # small-loop(the class's params)
            if e.params[j].est_fitted == SCHEMA_FITTED_KEEP and at < len(holds):
                made_keys.append(e.params[j].name.copy())
                made_values.append(member_host_estimator_value(holds[at]))
                at += 1
        if at == 0:
            return
        for j in range(len(e.params)):  # small-loop(the class's params)
            if e.params[j].est_fitted == SCHEMA_FITTED_KEEP:
                continue
            for k in range(len(keys)):  # small-loop(the method's given values)
                if keys[k] == e.params[j].name:
                    made_keys.append(keys[k].copy())
                    made_values.append(values[k].copy())
        swap(entry[].record.keys, made_keys)
        swap(entry[].record.values, made_values)
    except:
        pass


def member_state_outputs_from(entry: MemberStatePtr, handle: Int, method: SchemaMethod, call: MemberCall,
                              keys: List[String], values: List[SchemaValue], n_dst: Int, dsts: Int,
                              mut kept: List[ResultArray], publish: Bool,
                              walk: NativeDescriptorCall) raises -> List[Int]:
    """THE STATE OUTPUTS of a call of `method` on the state `handle` (whose `entry` it is): each state the member made
    minted through the ONE mint (`member_state_output_mint_from`), its holds taken ("self": `handle`; named params: their
    states), and written as two int64 words (family, handle) into its dst, or kept as a RESULT field of its name (int64
    [2]). The (kind, member handle) pair comes from the member's `call.out_state` words (an admit method) or from the
    output's export block [kind, member handle]. Answers the minted handles in output order. Interface version 13
    (lane wire-core; contract A3.5); the C library and the core verify run this one body. Once per call of a method
    that makes a state. `publish`, `walk`: `member_state_mint_from`'s."""
    ref plan = entry[].plan
    var minted = List[Int]()
    var taken_words = False
    var later = 0  # lane nn1b W1 (integ2): the state outputs after the first take call.out_states' pairs in order
    for k in range(len(method.out_kinds)):  # small-loop(the outputs of one method)
        if method.out_kinds[k] != SCHEMA_OUT_STATE:
            continue
        var kind = -1
        var member_handle = 0
        if call.out_state != 0 and not taken_words:
            kind = call.out_state_kind
            member_handle = call.out_state
            taken_words = True
        elif taken_words and call.out_states != 0:
            if later < call.out_state_count:
                var pairs = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=call.out_states)
                kind = Int(pairs[2 * later])
                member_handle = Int(pairs[2 * later + 1])
            later += 1
        elif k < len(method.out_blocks) and method.out_blocks[k] >= 0:
            var export = MemberCall(plan.route, entry[].state)
            export.block = method.out_blocks[k]
            _ = member_call(plan.member, MEMBER_OP_EXPORT, export)
            if export.block >= 0 and export.dst.given():
                var pair = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=export.dst.data)
                kind = Int(pair[0])
                member_handle = Int(pair[1])
        if member_handle == 0:
            continue  # an output its cond did not write (`out_when`) or the member made none this call
        var holds = List[Int]()
        var hold_bits = method.out_holds[k] if k < len(method.out_holds) else 0
        if (hold_bits & SCHEMA_HOLDS_SELF) != 0:
            holds.append(handle)
        var named = method.out_hold_params[k].copy() if k < len(method.out_hold_params) else String("")
        if named.byte_length() > 0:
            var more = member_state_kept_handles(method.params, keys, values, named)
            for h in range(len(more)):  # small-loop(the held params: one or two)
                holds.append(more[h])
        var index = method.out_state_index[k] if k < len(method.out_state_index) else -1
        # lane lm3c (2), wired by lane integ2: a state output of ANOTHER family (CausalLM.blocks: NN_BLOCK states)
        # mints in that family with that family's route of the member's kind. One compare for every other output
        var out_family = method.out_state_family[k] if k < len(method.out_state_family) else -1
        var made: Int
        if out_family >= 0 and out_family != plan.family:
            var other_plan = member_route(out_family, kind, plan.route.device, MEMBER_ROUTE_MODE_DEFAULT, -1)
            other_plan.kind = kind
            made = member_state_output_mint_from(out_family, kind, member_handle, index, other_plan, holds, publish,
                                                 walk)
        else:
            out_family = plan.family
            var new_plan = plan.copy()
            new_plan.kind = kind
            made = member_state_output_mint_from(plan.family, kind, member_handle, index, new_plan, holds, publish,
                                                 walk)
        if len(holds) > 0:
            _output_values(made, holds, keys, values)
        minted.append(made)
        var dst = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=dsts)[k] if k < n_dst and dsts != 0 else 0
        if dst != 0:
            var words = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=dst)
            words[0] = Int64(out_family)
            words[1] = Int64(made)
        else:
            var bytes = List[UInt8](length=16, fill=UInt8(0))
            var words = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(bytes.unsafe_ptr()))
            words[0] = Int64(out_family)
            words[1] = Int64(made)
            var name = method.out_names[k].copy() if k < len(method.out_names) else String("state")
            kept.append(ResultArray(name^, MEMBER_I64, 1, 2, 0, bytes^))
    return minted^


def member_state_outputs_plain(entry: MemberStatePtr, handle: Int, method: SchemaMethod, call: MemberCall,
                               keys: List[String], values: List[SchemaValue], n_dst: Int, dsts: Int,
                               mut kept: List[ResultArray]) raises -> List[Int]:
    """`member_state_outputs_from` for a library that holds no walk of a state that holds states (module note): the same
    outputs; a state output that holds states is refused in words. Once per call of a method that makes a state."""
    return member_state_outputs_from(entry, handle, method, call, keys, values, n_dst, dsts, kept, False,
                                     _walk_absent_v1)


def member_state_kept_handles(params: List[SchemaParam], keys: List[String], values: List[SchemaValue],
                               only: String) -> List[Int]:
    """The state handles of the C53 "keep" params among `keys` / `values` (a decode session made by name holds its
    block and state), or, with `only` non-empty, of the params named in `only` (a state output's "holds": names joined
    by ","). Interface version 13 (lane wire-core). One compare per param for an estimator with none; once per
    construction or state output."""
    var handles = List[Int]()
    var by_name = only.byte_length() > 0
    # lane audit-wire: the joined list is built only for a state output's "holds" (was built, with a string concat per
    # param, at EVERY construction by name, whose `only` is empty)
    var listed = ("," + only + ",") if by_name else String("")
    for j in range(len(params)):  # small-loop(the estimator's or method's parameters)
        var wanted = (listed.find("," + params[j].name + ",") >= 0 if by_name
                      else params[j].est_fitted == SCHEMA_FITTED_KEEP)
        if not wanted:
            continue
        for k in range(len(keys)):  # small-loop(the given values)
            if keys[k] == params[j].name and values[k].kind == SCHEMA_VALUE_ESTIMATOR and len(values[k].handles) > 0:
                handles.append(Int(values[k].handles[0]))
            elif keys[k] == params[j].name and values[k].kind == SCHEMA_VALUE_ESTIMATOR_LIST:
                # lane w600a: a "keep" LIST (an optimizer's `module`, several Sequentials): each state held
                for i in range(len(values[k].handles)):  # small-loop(the listed states: one to a few)
                    if values[k].handles[i] > 0:
                        handles.append(Int(values[k].handles[i]))
    return handles^
