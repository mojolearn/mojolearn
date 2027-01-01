# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SEED OF EVERY NESTED FIT (core/seed_stream.mojo EVERY FIT DRAWS): the one mechanism by which a search or a
meta-estimator gives each fit it makes of a nested estimator that names a RandomStream a seed of its own.

THE RULE. A fit admission counts the fits it makes of each nested estimator and gives each an index: the order the
fits would run one after another. It takes, in that order and before any of those fits goes to a worker, one seed
per fit from each stream the nested estimator names, from ITS SOURCE:
  - the RandomStream itself, for a fit the caller made (a search's fit, a meta-estimator's own fit: the calling
    thread, `SeedSource.top`);
  - for a meta-estimator fitted as ONE fit of another (a search's candidate on a fold, a member of a stack, a step of
    a fitted Pipeline), a RandomStream started from the one seed that fit was given (`seed_derived`: the value
    `RandomStream(seed).integers(0, 2**31)` returns at that call), so that its own fits, which may run on a worker,
    never touch the caller's stream and their seeds do not depend on the worker count.
A nested meta-estimator is given its seeds (one per stream below it, in the order its own plan lists them) as the
fit option words `seed_key_words` build; its fit reads them first (`seed_keys_given`) and hands the words on to none
of its own readers.

THE WORDS (`SeedFitWords`, was model_selection/msel_search_run.mojo `MselSeeded`): a fit's seed changes one or two of
its plan's NEW or fit option words; they are found by packing the nested estimator's values twice (`seed_fit_one`:
with the seeds, and as given) and kept with their places, so a fit pays a copy of those words, never a construction.
A nested meta-estimator's are its seed words, set as its fit option words (a nested meta-estimator carries no fit
option words of its own: ensemble/meta_admit.mojo C_PENDING).

Cost: nothing for a plan that names no stream (an empty spec list: one length test per nested fit). Otherwise one
draw (or one Philox block) and two schema packings per nested fit, on the admission's thread; nothing per row."""
from std.memory import bitcast
from core.abi.abi_core import MemberPlan
from core.member_families import MEMBER_FAMILY_TREE, MEMBER_FAMILY_FOREST, MEMBER_FAMILY_EXTRA_TREES
from core.member_route_rule import MEMBER_ROUTE_MODE_DEFAULT
from core.member_route_resolve import member_route, member_route_words
from core.member_schema import SchemaPacked, schema_words_staged_on
from core.member_schema_cache import schema_estimator_ref
from core.member_schema_types import SchemaEstimator, SchemaValue, SCHEMA_VALUE_INT
from core.seed_stream import SeedTaken, seed_draw, seed_marked
from core.seed_stream_words import SEED_STREAM_SPAN
from core.philox import philox4x32_10

#: the first fit option word of `seed_key_words` (a value no reader's own first word takes: a flag, a count or an
#: address is never this negative); then the number of seeds, then the seeds
comptime SEED_KEY_MARK: Float64 = -7.0e300

#: the meta member's family query (op PREDICT with MEMBER_FAMILY_QUERY, after its META_QUERY_SET_ESTIMATORS = 40): the
#: fit that follows is the caller's own, so its nested fits take their seeds from the streams themselves
#: (`SeedSource.top`); core/member_state_ops.mojo `_seed_fit` asks it, on the calling thread, before that fit
comptime SEED_QUERY_TOP = 41


struct SeedFitWords(Copyable, Movable):
    """THE SEED OF ONE FIT (module note, THE WORDS): the words the nested estimator's plan holds at the places its seeds
    pack into (`at` in its NEW words, `fit_at` in its fit option words), set on that fit's own plan copy (`apply`).
    Empty: the fit keeps its plan's words."""
    var at: List[Int]
    var words: List[Float64]
    var fit_at: List[Int]
    var fit_words: List[Float64]
    # the fit's whole fit option words when its seed packs into one (empty otherwise): a tree family's plan whose
    # option words are all 0 carries none (ensemble/meta_admit.mojo `meta_nested_carry`), so the fit takes these
    var fit_full: List[Float64]

    def __init__(out self):
        self.at = List[Int]()
        self.words = List[Float64]()
        self.fit_at = List[Int]()
        self.fit_words = List[Float64]()
        self.fit_full = List[Float64]()

    def empty(self) -> Bool:
        return len(self.at) == 0 and len(self.fit_at) == 0

    def apply(self, mut plan: MemberPlan):
        """This fit's seed words on `plan` (a unit's, a round's or the refit's own copy of its nested plan)."""
        for i in range(len(self.at)):  # small-loop(the seed's words: one or two)
            if self.at[i] < len(plan.params):
                plan.params[self.at[i]] = self.words[i]
        if len(self.fit_at) > 0 and len(plan.fit_options) == 0:
            plan.fit_options = self.fit_full.copy()  # (no option word was carried: nothing of the plan's to keep)
            return
        for i in range(len(self.fit_at)):  # small-loop(the seed's fit option words: none, one or two)
            if self.fit_at[i] < len(plan.fit_options):
                plan.fit_options[self.fit_at[i]] = self.fit_words[i]


def seed_fit_pack(ne: SchemaEstimator, keys: List[String], values: List[SchemaValue]) raises -> MemberPlan:
    """The NEW and fit option words a nested estimator's plan holds for these values: this library's route words of
    the staged packing (core/member_schema.mojo `schema_words_staged_on`), and its fit option words as
    ensemble/meta_admit.mojo `meta_nested_carry` carries them (a tree, forest or extra-trees plan whose words are all
    0 carries none). Nothing else: no state, no lent array, no splitter. At the meta-estimator's admission only: it
    looks the family's route up, which a member's own fit must not (a route row holds the member's address)."""
    var packed = schema_words_staged_on(ne, keys, values)
    var plan = member_route(ne.family, ne.kind, packed.device, MEMBER_ROUTE_MODE_DEFAULT, -1)
    _pack_words(ne, packed, plan)
    return plan^


def _pack_words(ne: SchemaEstimator, mut packed: SchemaPacked, mut plan: MemberPlan) raises:
    """`seed_fit_pack`'s words, written over those `plan` holds."""
    member_route_words(ne.family, ne.kind, plan, packed.words)
    var words = List[Float64]()
    swap(words, packed.words)
    plan.params = words^
    var zero_free = (ne.family == MEMBER_FAMILY_TREE or ne.family == MEMBER_FAMILY_FOREST
                     or ne.family == MEMBER_FAMILY_EXTRA_TREES)
    var nonzero = False
    for k in range(len(packed.fit_words)):  # small-loop(the option words of one nested estimator)
        nonzero = nonzero or bitcast[DType.uint64](packed.fit_words[k]) != 0
    plan.fit_options = packed.fit_words.copy() if nonzero or not zero_free else List[Float64]()


def seed_fit_streams(ne: SchemaEstimator, keys: List[String], values: List[SchemaValue]) -> List[Int]:
    """The streams one nested estimator's values name, in the order of its class's parameters (core/seed_stream.mojo
    THE ORDER), each once."""
    var streams = List[Int]()
    for j in range(len(ne.params)):  # small-loop(the class's parameters)
        for k in range(min(len(keys), len(values))):  # small-loop(the nested estimator's named values)
            if keys[k] != ne.params[j].name or not seed_marked(values[k]):
                continue
            var h = Int(values[k].handles[0])
            var seen = False
            for i in range(len(streams)):  # small-loop(the streams found: one or two)
                seen = seen or streams[i] == h
            if not seen:
                streams.append(h)
    return streams^


def seed_fit_one(ne: SchemaEstimator, keys: List[String], values: List[SchemaValue], base: MemberPlan,
                 streams: List[Int], seeds: List[Int64]) raises -> SeedFitWords:
    """One fit's seed words: the nested estimator's values with each value that names stream `streams[i]` made the
    integer `seeds[i]`, packed, and the words that differ from its own packing (`base`, `seed_fit_pack` of `values`)
    kept with their places."""
    var given = values.copy()
    for k in range(len(given)):  # small-loop(the nested estimator's named values)
        if not seed_marked(given[k]):
            continue
        var stream = Int(given[k].handles[0])  # (read once: the integer that replaces it names no stream)
        for i in range(len(streams)):  # small-loop(the streams of this fit: one or two)
            if stream == streams[i]:
                given[k] = SchemaValue(SCHEMA_VALUE_INT, 0.0, seeds[i], String(""))
                break
    # the same estimator's own plan with these words: no route lookup inside a member's fit
    var packed = schema_words_staged_on(ne, keys, given)
    var unit = base.copy()
    unit.params = List[Float64]()
    _pack_words(ne, packed, unit)
    var one = SeedFitWords()
    for i in range(min(len(unit.params), len(base.params))):  # small-loop(the NEW words: a few dozen)
        if bitcast[DType.uint64](unit.params[i]) != bitcast[DType.uint64](base.params[i]):
            one.at.append(i)
            one.words.append(unit.params[i])
    var longer = len(unit.fit_options) > len(base.fit_options)
    for i in range(len(unit.fit_options)):  # small-loop(the fit option words: a few)
        if longer or bitcast[DType.uint64](unit.fit_options[i]) != bitcast[DType.uint64](base.fit_options[i]):
            one.fit_at.append(i)
            one.fit_words.append(unit.fit_options[i])
    if len(one.fit_at) > 0:
        one.fit_full = unit.fit_options.copy()
    return one^


def seed_derived(key: Int64, index: Int) -> Int64:
    """Seed `index` (0, 1, ...) of the source a nested meta-estimator's fit was given `key` for (module note): what
    `RandomStream(key).integers(0, 2**31)` returns at its call `index` (core/seed_stream_words.mojo THE DRAW, stream id
    0). Host integer arithmetic: the same on every device and in every language."""
    # block 0 of stream id `index` under the key; the span is 2^31, so the multiply-shift of the first 64-bit word pair is
    # its top 31 bits and never rejects (randstreams/stream.mojo `rs_integer_at`; held to the stream's own draws by
    # tests/native/random_stream_nested_check.mojo)
    comptime assert SEED_STREAM_SPAN == UInt64(1) << 31, "the shift below is the span's"
    var k = UInt64(Int(key))
    var id = UInt64(index)
    var block = philox4x32_10(
        SIMD[DType.uint32, 4](UInt32(0), UInt32(0), UInt32(id & 0xFFFFFFFF), UInt32((id >> 32) & 0xFFFFFFFF)),
        SIMD[DType.uint32, 2](UInt32(k & 0xFFFFFFFF), UInt32((k >> 32) & 0xFFFFFFFF)),
    )
    return Int64(Int(block[1] >> 1))


def seed_key_words(seeds: List[Int64]) -> SeedFitWords:
    """The words that give a nested meta-estimator's fit its seeds (module note): its fit option words
    [SEED_KEY_MARK, n, seed 1, ..., seed n]."""
    var one = SeedFitWords()
    one.fit_full.append(SEED_KEY_MARK)
    one.fit_full.append(Float64(len(seeds)))
    for i in range(len(seeds)):  # small-loop(one seed per stream below it)
        one.fit_full.append(Float64(Int(seeds[i])))
    for i in range(len(one.fit_full)):  # small-loop(the words just made)
        one.fit_at.append(i)
        one.fit_words.append(one.fit_full[i])
    return one^


def seed_keys_given(params: Int, count: Int) -> List[Int64]:
    """The seeds `seed_key_words` gave a meta-estimator's fit, read from its fit option words (`params` their address,
    `count` their number); empty when they are not that form. Three compares for every other fit."""
    var seeds = List[Int64]()
    if params == 0 or count < 3:
        return seeds^
    var words = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=params)
    if words[unsafe_offset=0] != SEED_KEY_MARK or Int(words[unsafe_offset=1]) != count - 2:
        return seeds^
    for i in range(count - 2):  # small-loop(one seed per stream below it)
        seeds.append(Int64(Int(words[unsafe_offset=2 + i])))
    return seeds^


struct SeedSpec(Copyable, Movable):
    """One nested estimator of a meta-estimator whose fits take seeds (module note): `v` its index among the
    meta-estimator's nested plans; `meta` True for a nested meta-estimator (given one seed per stream below it), else a
    leaf with its class (`index`), named values, own packing (`base`) and the streams its values name (`handles`);
    `at[i]` the place of its i-th stream in the meta-estimator's list of streams (`SeedSource`'s)."""
    var v: Int
    var meta: Bool
    var index: Int
    var keys: List[String]
    var values: List[SchemaValue]
    var base: MemberPlan
    var handles: List[Int]
    var at: List[Int]

    def __init__(out self):
        self.v = -1
        self.meta = False
        self.index = -1
        self.keys = List[String]()
        self.values = List[SchemaValue]()
        self.base = MemberPlan()
        self.handles = List[Int]()
        self.at = List[Int]()


def seed_stream_at(mut streams: List[Int], handle: Int) -> Int:
    """The place of `handle` in a meta-estimator's list of streams, added at the end when it is new."""
    for i in range(len(streams)):  # small-loop(the streams below one meta-estimator: one or two)
        if streams[i] == handle:
            return i
    streams.append(handle)
    return len(streams) - 1


struct SeedSource(Copyable, Movable):
    """Where ONE fit of a meta-estimator takes its nested fits' seeds (module note): `top` from the streams themselves
    (its caller's thread), else, with `keys` (one per stream of its list), from the streams started from them,
    `counts` the seeds each has given; neither: its nested fits keep the seeds their plans were packed with (a fit
    given no seed words: none is drawn on a worker)."""
    var top: Bool
    var keys: List[Int64]
    var counts: List[Int]

    def __init__(out self):
        self.top = False
        self.keys = List[Int64]()
        self.counts = List[Int]()

    def live(self, streams: Int) -> Bool:
        return self.top or (streams > 0 and len(self.keys) == streams)

    def next(mut self, streams: List[Int], p: Int, mut taken: SeedTaken) raises -> Int64:
        """The next seed of stream `p` of the meta-estimator's list."""
        if self.top:
            return seed_draw(streams[p], taken)
        while len(self.counts) < len(self.keys):  # small-loop(one counter per stream, set once per fit)
            self.counts.append(0)
        var seed = seed_derived(self.keys[p], self.counts[p])
        self.counts[p] += 1
        return seed


def seed_unit_words(specs: List[SeedSpec], streams: List[Int], mut source: SeedSource, v: Int) raises -> SeedFitWords:
    """THE SEED OF THE NEXT FIT a meta-estimator makes of its nested plan `v` (module note): empty when `v` names no
    stream or the fit has no source; else one seed from `source` per stream it names, as its plan's words (a leaf) or
    its seed words (a nested meta-estimator). Called on the meta-estimator's thread, in the order its fits would run one
    after another, before they go to its workers."""
    if len(specs) == 0 or not source.live(len(streams)):
        return SeedFitWords()
    for s in range(len(specs)):  # small-loop(the nested estimators that name a stream: a few)
        if specs[s].v != v:
            continue
        var taken = SeedTaken()
        var seeds = List[Int64](capacity=len(specs[s].at))
        for i in range(len(specs[s].at)):  # small-loop(the streams it names: one or two)
            seeds.append(source.next(streams, specs[s].at[i], taken))
        return _spec_words(specs[s], seeds)
    return SeedFitWords()


def _spec_words(spec: SeedSpec, seeds: List[Int64]) raises -> SeedFitWords:
    """One fit's words of the nested estimator `spec` given `seeds`, one per stream it names: a leaf's plan words, a
    nested meta-estimator's seed words."""
    if spec.meta:
        return seed_key_words(seeds)
    ref ne = schema_estimator_ref(spec.index)[]
    return seed_fit_one(ne, spec.keys, spec.values, spec.base, spec.handles, seeds)


def seed_search_words(specs: List[SeedSpec], streams: List[Int], mut source: SeedSource, candidates: Int, slots: Int,
                      folds: Int, runs: Int, refit: Bool, mut seeded: List[SeedFitWords],
                      mut seeded_refit: List[SeedFitWords]) raises:
    """THE SEED OF EVERY FIT OF A SEARCH (module note), in the order the fits would run one after another: `runs` times
    (permutation_test_score: the base target, then each permutation; else once), each of `slots` candidate slots
    (candidate c = slot mod `candidates`: a halving search by samples has one slot per iteration and candidate,
    iteration-major), each of `folds` folds, one seed from `source` per stream the candidate names (`specs`, `v` the
    candidate); then, with `refit`, one more per stream of the list, the refit seed of every candidate that names it. The
    caller's own search draws from the streams at its fit admission (model_selection/meta_admit_search.mojo); a search
    fitted as ONE fit of another meta-estimator takes them from the seeds that fit was given, at its fit
    (ensemble/ensemble_member.mojo `_fit_search_body`), so every fold of a cross-validated search has seeds of its own.
    On the fit's thread, before any unit goes to a worker. Metadata only: one schema packing per fit, nothing per row."""
    var spec_at = List[Int](length=max(candidates, 1), fill=-1)
    for s in range(len(specs)):  # small-loop(the candidates that name a stream)
        if specs[s].v >= 0 and specs[s].v < candidates:
            spec_at[specs[s].v] = s
    var taken = SeedTaken()
    seeded = List[SeedFitWords](capacity=runs * slots * folds)
    for _ in range(runs):  # driver-loop: over the runs of one fit (permutation_test_score's targets)
        for sl in range(slots):  # driver-loop: over the candidate slots
            var s = spec_at[sl % max(candidates, 1)]
            for _ in range(folds):  # driver-loop: over the folds (one fit each)
                if s < 0:
                    seeded.append(SeedFitWords())
                    continue
                var seeds = List[Int64](capacity=len(specs[s].at))
                for i in range(len(specs[s].at)):  # small-loop(the candidate's streams: one or two)
                    seeds.append(source.next(streams, specs[s].at[i], taken))
                seeded.append(_spec_words(specs[s], seeds))
    seeded_refit = List[SeedFitWords]()
    if not refit:
        return
    var drawn = List[Int64](capacity=len(streams))
    for p in range(len(streams)):  # small-loop(the streams any candidate names, first named first)
        drawn.append(source.next(streams, p, taken))
    for c in range(candidates):  # driver-loop: over the candidates (the refit's words of each)
        var s = spec_at[c]
        if s < 0:
            seeded_refit.append(SeedFitWords())
            continue
        var seeds = List[Int64](capacity=len(specs[s].at))
        for i in range(len(specs[s].at)):  # small-loop(the candidate's streams: one or two)
            seeds.append(drawn[specs[s].at[i]])
        seeded_refit.append(_spec_words(specs[s], seeds))
