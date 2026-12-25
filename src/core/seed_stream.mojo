# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A RandomStream GIVEN AS A SEED (Andrew, 2026-12-16): `random_state`, `seed` or `rng` of any public call takes None, an
integer or a `RandomStream`, in every language. One rule, here and in core/member_state_ops.mojo (`member_seed_*`), never
per class:

  None            as before (core/seed_none.mojo: splitters and samplers draw fresh randomness, fits and searches are fixed)
  an integer      as before: the same seed at every call
  a RandomStream  every public call that needs a seed draws ONE from the stream for each parameter that holds it, so a
                  second split or fit differs from the first, and a stream put back to the same state repeats them all

THE DRAW (core/seed_stream_words.mojo): the value the stream's next `integers(0, 2**31)` returns, two 32-bit words, the
stream's call counter up by one. Host integers: the same on every device and in every language. `fit` with a stream is
therefore `set_params(random_state=stream.integers(0, 2**31)).fit()` written by the core.

THE CALLS THAT DRAW (`seed_method_draws`): a fit (and the first `partial_fit`: later steps go on with its seed), a
splitter's `split`, ParameterSampler's iteration, GaussianMixture's `sample`, the conformal classes' `fit`,
`conformalize` and `fit_conformalize`, an explainer's `shap_values`, NearestNeighborMatch's `match`, and a function or a
method given the stream as its own argument. Nothing else draws: get_n_splits, predict, get_params, clone and save leave
the stream where it is. A call refused after it drew has used its seeds (core/seed_stream_words.mojo NO GIVING BACK). A
class with none of these calls (a neural layer, a RandomStream given a stream as its seed, a Sobol sequence) reads its
seed when it is made, so it draws then.

THE ORDER, when one call has several: the parameters in the schema's order, the call's own first, then each nested
estimator's and the `cv` splitter's, depth first. All are drawn on the calling thread BEFORE any work is handed to
workers, so the result does not depend on their number.
EVERY FIT DRAWS (Andrew, 2026-12-16): an estimator given a stream inside a search (GridSearchCV, RandomizedSearchCV, the
halving searches) or a cross-validation function (cross_validate, cross_val_score, cross_val_predict, validation_curve,
learning_curve, permutation_test_score) draws a new seed for EVERY fit, as scikit-learn's clones do from their shared
generator. The search's or the function's own seeds and its `cv` splitter's come first (the folds are made before any
fit), then one seed per fit in the order the fits would run one after another: candidate, then fold (a halving search:
iteration, candidate, fold, a seed kept for every candidate of every iteration; permutation_test_score: the base target,
then each permutation), then the refit. All are drawn by the search's fit admission before its units go to the workers
(model_selection/meta_admit_search.mojo `_search_admit`), so the result is the same at any n_jobs. An integer keeps giving
every fit the same seed. A search that is itself fitted by another meta-estimator or by one of those functions
(cross_val_score of a GridSearchCV, a OneVsRest over one) counts as ONE fit there: it is given one seed per stream below
it for each of those fits, and draws nothing itself.
THE SAME FOR EVERY META-ESTIMATOR, AT ANY DEPTH (core/seed_fit_words.mojo THE RULE, one mechanism with the searches'): a
meta-estimator's fit counts the fits it makes of each nested estimator that names a stream and gives each its own seed,
in the order they would run one after another (OneVsRest: class; MultiOutput: output; calibration: fold, then the full
fit; stacking: the order its units are set up; Voting, a Pipeline's steps, FeatureUnion, ColumnTransformer and
TransformedTargetRegressor: one fit each; RFE: each elimination round, then the final fit), drawn on its own thread
before its workers run them. A nested meta-estimator's fit counts as one: it is given one seed per stream below it, and
its own fits take theirs from a RandomStream started from that seed, so nothing below the caller's own fit draws from
the caller's stream on a worker (a search over a Pipeline whose step names a stream: one seed per (candidate, fold) and
the refit, each Pipeline fit's step from it). The multi-device parallel_model_selection.cross_val_score makes one copy of
the estimator per fold, in fold order, each with its own seeds (core/member_state_ops.mojo `member_seed_fold_copies`);
each fold's copy is fitted from its settings on a device unit, so the fits inside one fold of a meta-estimator or a
search there take that fold's one seed per stream (the help says so).
As in scikit-learn, where a meta-estimator sets its members' random_state from its OWN (Bagging, AdaBoost:
`_set_random_states`), a stream a member names is never drawn: the meta-estimator's own seed decides; a Bagging whose
member is itself a meta-estimator gives member u, for each stream below it, the u-th seed of a RandomStream started
from its own seed (ensemble/ensemble_member.mojo `_fit_bag`), and keeps an integer below it (scikit-learn would reset
it; the help says so); and OutputCode's, a chain's, RFECV's, SequentialFeatureSelector's and SelectFromModel's rules
are not here because Mojolearn has none of those classes. IterativeImputer draws one seed per fit for its estimator,
which every step of that fit takes, as scikit-learn's per-step clones each start from a copy of the generator (the
help says so). The conformal classes and the causal estimators likewise: a call that draws (`fit`, `conformalize`,
`match`, ...) draws one seed per stream for its own parameters and one for each nested estimator
(core/member_state_ops.mojo `_seed_into`, a copy of it per call), and every fit of that estimator inside the call (a
fold of a cross-conformal or a cross-fitted learner) takes that one seed, as MAPIE's and EconML's per-fold clones each
start from a copy of the generator (the help says so: tools/ops/gen_member_schema.py SEED_DOCS).

HOW A VALUE SAYS IT. A stream given for a seed parameter is kept as an INT value (the seed last drawn, 0 before the
first) whose `handles` holds the stream's handle (`seed_marked`). Every reader of the named values meets an integer, as it
always did; a copy of the value carries the stream with it (a clone, a search's copy of its base estimator), so they all
share the ONE stream, as scikit-learn's clones share a RandomState. get_params answers the stream; a saved state holds
the stream too, at its position (core/member_meta_archive.mojo A RandomStream GIVEN AS A SEED), so a loaded estimator goes
on with a stream of its own; so does a model file (mojolearn_model_save). The state holds the stream's state alive
(core/member_state_table.mojo `member_state_hold_more`).

LIFETIME. Every state whose values (its own, its grid's, its kept copies of its nested estimators') name a stream holds
the stream's state (`seed_handles`), so the user may close or free the stream at once: the estimator goes on drawing from
it, and the stream's memory goes with the last holder. Only a stream freed BEFORE it is given is refused, in the state
table's words.

THREADS. A draw takes its place under the stream's own lock word (randstreams/stream_member.mojo `_turn`): two threads on
one stream get two different seeds, in the order they arrive, and no draw is lost or repeated; give each thread its own
stream id for an order that does not depend on timing. A forked child takes over a word its parent's thread held.

LIBRARIES. The draw is the member entry of the library that made the stream, on that library's state and lock word, so a
stream of the GPU library seeds an estimator made with device='cpu' and the other way round. A construction or function
call that one library hands whole to the other draws in the library that runs it, never in both
(core/member_state_ops.mojo `member_seed_elsewhere`).

Cost: nothing while no stream was ever given in the process: each seed step of a fit, call, mint, set_params and
function call is behind one load and compare of the state table's word (core/member_state_table.mojo
`member_state_streams_seen`). After that, one kind compare per value for a construction or call given none and one
integer compare for a fit. Draws: once per call that has a stream, before its workers; nothing per row."""
from core.member_abi import (
    MemberCall, member_call, MEMBER_OP_TRANSFORM, MEMBER_OP_FIT, MEMBER_OP_PARTIAL_FIT, MEMBER_FAMILY_QUERY,
)
from core.member_families import (
    MEMBER_FAMILY_RANDSTREAM, MEMBER_FAMILY_SPLIT, MEMBER_FAMILY_ENSEMBLE, MEMBER_FAMILY_CONFORMAL, MEMBER_FAMILY_EXPLAIN,
    MEMBER_FAMILY_MIXTURE, MEMBER_FAMILY_CAUSAL,
)
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_types import (
    SchemaEstimator, SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_ESTIMATOR, SCHEMA_VALUE_ESTIMATOR_LIST,
)
from core.member_state_table import member_state_find_held, member_state_streams_note
from core.seed_stream_words import SEED_STREAM_TAKE

#: `MemberSchemaRecord.seeds`: the state's own values (or its grid's) hold a stream / a state it names does
comptime SEED_OWN = 1
comptime SEED_NESTED = 2
#: while a call that drew runs on the state: its values hold the seeds of THIS call, so nothing inside it draws again
comptime SEED_DRAWN = 4
#: `seed_method_draws`
comptime SEED_DRAWS_NONE = 0
comptime SEED_DRAWS_OWN = 1
comptime SEED_DRAWS_ALL = 2


def seed_param_name(name: String) -> Bool:
    """Whether `name` (or the part after its last "__") is a seed parameter's: the three names the public API uses."""
    return (name == "random_state" or name == "seed" or name == "rng" or name.endswith("__random_state")
            or name.endswith("__seed") or name.endswith("__rng"))


def seed_is_stream(handle: Int) -> Bool:
    """Whether `handle` is a live RandomStream of any library of this process. Once per state given for a seed
    parameter."""
    try:
        var entry = member_state_find_held(handle)
        return entry[].family == MEMBER_FAMILY_RANDSTREAM and entry[].record.name == "RandomStream"
    except:
        return False


def seed_marked(value: SchemaValue) -> Bool:
    """The value is a stream given as a seed (module note). One compare for every other value."""
    return value.kind == SCHEMA_VALUE_INT and len(value.handles) > 0


def seed_value_of(stream: Int) -> SchemaValue:
    """A stream given as a seed, before its first draw. The process notes that one was given (COST below)."""
    member_state_streams_note()
    var value = SchemaValue(SCHEMA_VALUE_INT, 0.0, Int64(0), String(""))
    value.handles.append(Int64(stream))
    return value^


def seed_value_given(name: String, mut value: SchemaValue):
    """A value given for parameter `name`: a RandomStream's state given for a seed parameter becomes the marked value;
    anything else stays as it is (a stream given for another parameter is refused there in its own words). One kind
    compare for a value that is no state."""
    if value.kind != SCHEMA_VALUE_ESTIMATOR or len(value.handles) != 1 or not seed_param_name(name):
        return
    var stream = Int(value.handles[0])
    if seed_is_stream(stream):
        value = seed_value_of(stream)


def seed_stream_value(var value: SchemaValue) -> SchemaValue:
    """What get_params answers for a marked value: the stream's state, as it was given (the seed when the stream is
    gone: a copy handed out after its maker let the stream go); any other value as it is, moved through (no copy: one
    compare per get_params key)."""
    if not seed_marked(value) or not seed_is_stream(Int(value.handles[0])):
        return value^
    var handles: List[Int64] = [value.handles[0]]
    return SchemaValue(SCHEMA_VALUE_ESTIMATOR, handles^, List[String]())


struct SeedTaken(Movable):
    """The streams one call drew from, in draw order (a stream once per draw): what the call holds alive while it puts
    values in place (core/member_state_ops.mojo `_seed_foreign`). Nothing is given back (module note)."""
    var streams: List[Int]

    def __init__(out self):
        self.streams = List[Int]()


def seed_draw(stream: Int, mut taken: SeedTaken) raises -> Int64:
    """One seed from the stream (module note, THE DRAW), noted in `taken`. Refused in the stream's words when its 2**32
    calls are made, or in the state table's when it is gone (it is held by every state that names it, so only a stream
    freed before it was given is)."""
    var entry = member_state_find_held(stream)
    var call = MemberCall(entry[].plan.route, entry[].state)
    call.flags = MEMBER_FAMILY_QUERY
    call.block = SEED_STREAM_TAKE
    _ = member_call(entry[].plan.member, MEMBER_OP_TRANSFORM, call)
    taken.streams.append(stream)
    return Int64(Int(call.value))


def seed_redraw(mut value: SchemaValue, mut taken: SeedTaken, keep: Bool) raises:
    """A marked value set to the next seed of its stream; with `keep` it still names the stream."""
    var stream = value.handles[0]
    var seed = seed_draw(Int(stream), taken)
    value = SchemaValue(SCHEMA_VALUE_INT, 0.0, seed, String(""))
    if keep:
        value.handles.append(stream)


def seed_given_draw(keys: List[String], mut values: List[SchemaValue], mut taken: SeedTaken) raises:
    """The streams given to ONE call as its own arguments, each made the seed it draws (the call's values are read once:
    nothing keeps the stream). Two in one call draw in the order random_state, rng, seed, whatever order the caller's
    language sent them in. One compare per value for a call without one."""
    var given = False
    for k in range(len(values)):  # small-loop(the call's named values)
        given = given or seed_marked(values[k])
    if not given:
        return
    var order: List[String] = ["random_state", "rng", "seed"]
    for o in range(len(order)):  # small-loop(the three seed names)
        for k in range(len(values)):  # small-loop(the call's named values)
            if seed_marked(values[k]) and keys[k] == order[o]:
                seed_redraw(values[k], taken, False)


def seed_method_draws(family: Int, operation: Int, name: String, fitted: Bool) -> Int:
    """What a call of method `name` draws (module note, THE CALLS THAT DRAW): nothing, the state's own streams, or its
    nested estimators' too. `fitted`: a partial step of a fitted state goes on with its seed."""
    if operation == MEMBER_OP_FIT:
        return SEED_DRAWS_ALL
    if operation == MEMBER_OP_PARTIAL_FIT:
        return SEED_DRAWS_NONE if fitted else SEED_DRAWS_ALL
    if family == MEMBER_FAMILY_SPLIT:
        return SEED_DRAWS_OWN if operation == MEMBER_OP_TRANSFORM else SEED_DRAWS_NONE
    if family == MEMBER_FAMILY_CONFORMAL:
        if name == "fit" or name == "fit_conformalize":
            return SEED_DRAWS_ALL
        return SEED_DRAWS_OWN if name == "conformalize" else SEED_DRAWS_NONE
    if family == MEMBER_FAMILY_EXPLAIN:
        return SEED_DRAWS_OWN if name == "shap_values" else SEED_DRAWS_NONE
    if family == MEMBER_FAMILY_MIXTURE:
        return SEED_DRAWS_OWN if name == "sample" else SEED_DRAWS_NONE
    if family == MEMBER_FAMILY_CAUSAL:
        return SEED_DRAWS_ALL if name == "match" else SEED_DRAWS_NONE
    return SEED_DRAWS_NONE


def seed_class_draws(e: SchemaEstimator) -> Bool:
    """Whether a state of class `e` draws at its calls; False: it reads its seed when it is made, so it draws then. Once
    per construction or set_params given a stream."""
    if e.family == MEMBER_FAMILY_SPLIT:
        return True  # (the resampling methods too: a test given one draws)
    for m in range(len(e.methods)):  # small-loop(the class's methods)
        if seed_method_draws(e.family, e.methods[m].op, e.methods[m].name, False) != SEED_DRAWS_NONE:
            return True
    return False


def _add(mut held: List[Int], handle: Int):
    for k in range(len(held)):  # small-loop(the handles one state holds: a few)
        if held[k] == handle:
            return
    held.append(handle)


def seed_handles(record: MemberSchemaRecord, mut held: List[Int]) -> Int:
    """The states a state must hold for its streams, appended to `held` (each once): every stream its values, its grid
    or its copies of its nested estimators' values name, and a splitter it names that holds one. Answers the record's
    `seeds` word. One kind compare per value and one table read per nested handle; once per construction, set_params,
    and fit of a meta-estimator."""
    var word = 0
    for k in range(len(record.values)):  # small-loop(the state's named values)
        ref v = record.values[k]
        if seed_marked(v):
            word |= SEED_OWN
            _add(held, Int(v.handles[0]))
        elif v.kind == SCHEMA_VALUE_ESTIMATOR or v.kind == SCHEMA_VALUE_ESTIMATOR_LIST:
            word |= _seed_nested(v, held)
    for k in range(len(record.grid_values)):  # small-loop(a search's candidate values)
        if seed_marked(record.grid_values[k]):
            word |= SEED_OWN
            _add(held, Int(record.grid_values[k].handles[0]))
    for u in range(len(record.nested_values)):  # small-loop(a meta-estimator's nested estimators)
        for k in range(len(record.nested_values[u])):  # small-loop(one nested estimator's named values)
            ref v = record.nested_values[u][k]
            if seed_marked(v):
                word |= SEED_NESTED
                _add(held, Int(v.handles[0]))
            elif v.kind == SCHEMA_VALUE_ESTIMATOR or v.kind == SCHEMA_VALUE_ESTIMATOR_LIST:
                word |= _seed_nested(v, held)
    return word


def _seed_nested(v: SchemaValue, mut held: List[Int]) -> Int:
    """SEED_NESTED when a state the value names holds a stream. A splitter that does is held (the fit reads it), and so is
    a meta-estimator: a state's own copies of nested values (`record.nested_values`) reach one level, so the streams
    two or more levels below are found, and kept alive, through it. Without the hold a clone of a Pipeline over a
    VotingClassifier lost its stream when the clone's maker freed the inner copy, and every fit took seed 0."""
    var word = 0
    for i in range(len(v.handles)):  # small-loop(one value's nested states)
        if v.handles[i] <= 0:
            continue
        try:
            var entry = member_state_find_held(Int(v.handles[i]))
            if entry[].record.seeds != 0:
                word = SEED_NESTED
                if entry[].family == MEMBER_FAMILY_SPLIT or entry[].family == MEMBER_FAMILY_ENSEMBLE:
                    _add(held, Int(v.handles[i]))
        except:
            pass  # (freed by its maker: the state's own copy of its values, above, says)
    return word


def seed_marks_copy(src: MemberSchemaRecord, mut dst: MemberSchemaRecord):
    """A clone made from its source's SETTINGS (bytes hold the integers only) names its source's streams again: its own
    values by name, its grid's and its nested estimators' by position. Nothing when the source has none."""
    if src.seeds == 0:
        return
    _marks_by_name(src.keys, src.values, dst.keys, dst.values)
    for k in range(min(len(src.grid_values), len(dst.grid_values))):  # small-loop(a search's candidate values)
        if seed_marked(src.grid_values[k]):
            dst.grid_values[k] = src.grid_values[k].copy()
    for u in range(min(len(src.nested_values), len(dst.nested_values))):  # small-loop(the nested estimators)
        if src.nested_index[u] == dst.nested_index[u]:
            _marks_by_name(src.nested_keys[u], src.nested_values[u], dst.nested_keys[u], dst.nested_values[u])


def _marks_by_name(src_keys: List[String], src_values: List[SchemaValue], dst_keys: List[String],
                   mut dst_values: List[SchemaValue]):
    for k in range(len(src_values)):  # small-loop(one estimator's named values)
        if not seed_marked(src_values[k]):
            continue
        for j in range(len(dst_keys)):  # small-loop(the clone's named values)
            if dst_keys[j] == src_keys[k]:
                dst_values[j] = src_values[k].copy()
