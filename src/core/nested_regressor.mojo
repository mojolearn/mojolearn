# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A REGRESSOR FITTED INSIDE ANOTHER MEMBER'S FIT (lane w849): the caller's side. RANSACRegressor(estimator=<a
regressor>) fits a copy of that regressor on every trial's rows and on the consensus rows (x_linear/linext_member.mojo
`_ransac_nested`). The regressor is cloned once, when the holder is made, as a meta-estimator clones its nested one
(ensemble/meta_admit.mojo `meta_nested_of_handle`: its construction words, its fit and call options, its lent arrays, a
nested meta-estimator's own plan), so any regressor of the library is taken, a pipeline too. DRLearner's model_final and its
featurizer, a transformer, are held the same way (causal/final_model.mojo, lane w1061).

THE LATE ENTRY, as core/nested_clusterer.mojo: the clone and its fit need the resolver, which imports the holder's
member, so the holder calls ensemble/nested_regressor_entry.mojo `nested_regressor_v1` through the late-bound slot
(core/member_late_entry.mojo), published by core/member_state_ops.mojo `member_state_publish_late` before the holder is
made by name.

A leaf: no member, no route. One late-entry read (a lock and a scan of a few entries) per call, never per row."""
from core.entry_table import EntryRef, entry_ref_call
from core.member_late_entry import member_late_entry

#: the late-bound slot's key (core/nested_clusterer.mojo NESTED_CLUSTERER_LATE_KEY names the others)
comptime NESTED_REGRESSOR_LATE_KEY = -1007
#: ints [the caller's state handle, the holder's random_state (-1: the estimator keeps its own)] -> the clone's handle
comptime NESTED_REGRESSOR_OPEN = 1
#: ints [the clone's handle]
comptime NESTED_REGRESSOR_CLOSE = 2
#: ints [the clone's handle] -> the NESTED_FACT_* bits
comptime NESTED_REGRESSOR_FACTS = 3
#: addresses [X, y (0: a transformer's fit), the sample weights or 0], each a host address or (NESTED_FACT_SLOTS) a slot's
#: word, ints [the clone's handle, n, d, t] -> the fitted state
comptime NESTED_REGRESSOR_FIT = 4
#: addresses [X, the float32 n x t predictions (each a host address or a hand-off slot's word)], ints [the clone's handle,
#: the state, n, d, t] -> the call's `crossed`
comptime NESTED_REGRESSOR_PREDICT = 5
#: ints [the clone's handle, the state]
comptime NESTED_REGRESSOR_FREE = 6
#: ints [the clone's handle, the state] -> the columns of a fitted transformer's answer
comptime NESTED_REGRESSOR_WIDTH = 7
#: addresses [X, the float32 n x k answer], ints [the clone's handle, the state, n, d, k]
comptime NESTED_REGRESSOR_TRANSFORM = 8
#: ints [the clone's handle, the state] -> a new fitted state of its own, the caller's (DRLearner's models_final_; lane w1106g)
comptime NESTED_REGRESSOR_COPY = 9

#: the clone is a LinearRegression; its fit_intercept; its positive
comptime NESTED_FACT_LINEAR = 1
comptime NESTED_FACT_INTERCEPT = 2
comptime NESTED_FACT_POSITIVE = 4
#: several fits and calls of the clone may run at once on the host's workers
comptime NESTED_FACT_PARALLEL = 8
#: the clone is a search, or a meta-estimator over one: each fit admits it again, which runs under the process lock, so its
#: holder's calls are not MEMBER_GIL_FREE
comptime NESTED_FACT_SEARCHES = 16
#: the clone fits on the X and the y of hand-off slots, and predicts from an X in one (the words NESTED_REGRESSOR_FIT and
#: _PREDICT then take); its fit reads the sample weights of one too
comptime NESTED_FACT_SLOTS = 32
comptime NESTED_FACT_SLOT_WEIGHTS = 64
#: the clone is a transformer that fits on the X of a hand-off slot, and whose transform reads one and leaves its answer in
#: one (the words NESTED_REGRESSOR_FIT and _TRANSFORM then take)
comptime NESTED_FACT_SLOT_TRANSFORMS = 128


def _run(operation: Int, addresses: List[Int], ints: List[Int]) raises -> Int:
    var entry = EntryRef(member_late_entry(NESTED_REGRESSOR_LATE_KEY, String("nested regressor")), 0)
    return entry_ref_call(entry, operation, addresses, ints, List[Float64]())


def nested_regressor_open(handle: Int, seed: Int) raises -> Int:
    """The clone of the live estimator state `handle`, its random_state (where it has one) `seed`, or its own for -1; the
    holder closes it."""
    return _run(NESTED_REGRESSOR_OPEN, List[Int](), [handle, seed])


def nested_regressor_close(clone: Int):
    """Never raises (a holder's FREE never raises)."""
    try:
        _ = _run(NESTED_REGRESSOR_CLOSE, List[Int](), [clone])
    except:
        pass


def nested_regressor_facts(clone: Int) raises -> Int:
    return _run(NESTED_REGRESSOR_FACTS, List[Int](), [clone])


def nested_regressor_fit(clone: Int, x: Int, y: Int, weights: Int, n: Int, d: Int, t: Int) raises -> Int:
    """A new state fitted on the float32 rows, which it may borrow: they outlive it. The caller frees it."""
    return _run(NESTED_REGRESSOR_FIT, [x, y, weights], [clone, n, d, t])


def nested_regressor_predict(clone: Int, state: Int, x: Int, n: Int, d: Int, t: Int, dst: Int) raises -> Int:
    """The float32 n x t predictions at the host address `dst`, or in the hand-off slot a negative one names. Answers how
    many steps of the prediction came to host memory (core/member_abi.mojo `MemberCall.crossed`)."""
    return _run(NESTED_REGRESSOR_PREDICT, [x, dst], [clone, state, n, d, t])


def nested_transformer_width(clone: Int, state: Int) raises -> Int:
    return _run(NESTED_REGRESSOR_WIDTH, List[Int](), [clone, state])


def nested_transformer_apply(clone: Int, state: Int, x: Int, n: Int, d: Int, k: Int, dst: Int) raises:
    """The fitted transformer's float32 answer of the n x d rows at `x`, k = `nested_transformer_width` columns, at `dst`."""
    _ = _run(NESTED_REGRESSOR_TRANSFORM, [x, dst], [clone, state, n, d, k])


def nested_regressor_copy(clone: Int, state: Int) raises -> Int:
    """A new state of the state table, fitted as the clone's `state` is; the caller owns it."""
    return _run(NESTED_REGRESSOR_COPY, List[Int](), [clone, state])


def nested_regressor_free(clone: Int, state: Int):
    """Never raises: it runs on refusal paths too."""
    if state == 0:
        return
    try:
        _ = _run(NESTED_REGRESSOR_FREE, List[Int](), [clone, state])
    except:
        pass
