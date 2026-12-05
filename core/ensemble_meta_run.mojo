# SPDX-License-Identifier: Apache-2.0
"""THE META DOOR'S ARITHMETIC, Python-free (lane FW-ENS, wave 6): the work the meta-estimators' public door
(bindings/trees_public_meta_door.mojo) did on data itself, moved here UNCHANGED so that the door keeps only
UNPACK (Python objects to typed values), one typed call and PACK. The door still drives nested estimators
through their own public methods (adapter work, it stays there); what is here is the arithmetic around them.

  * `meta_vote_dispatch`: which typed vote RUN (xtrees/trees_meta_vote_run.mojo) a Voting* predict /
    predict_proba / transform or a MultiOutputRegressor predict runs, by its kind and widths (the door's
    `_vote_dispatch`).
  * `meta_f64_zero`: one zero pass over a float64 accumulator (the door's `_vote_zero` on a refused vote round;
    core/ensemble_member.mojo `_zero_dst` before a META vote RUN: ONE body, two callers, the same stores).

No Python, no allocation that the door's code did not make, the same order of the same operations: no value
changes.
"""
from core.entry_table import EntryRef
from xtrees.trees_meta_vote_run import (
    VoteMember, VoteRows, vote_soft_run, vote_codes_run, vote_regress_run, vote_transform_run,
)

comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]

# The vote kinds of the door (bindings/trees_public_meta_door.mojo `_VOTE_*`): only the regressor kind
# changes which RUN is selected here.
comptime META_VOTE_REGRESS = 2


def meta_f64_zero(acc: Int, count: Int):
    """`count` float64 words at `acc` set to +0.0, in index order (the door's `_vote_zero`: a refused vote
    round may have written part of its scratch; core `_zero_dst`: the accumulator a META vote RUN sums into)."""
    var p = _F64P(unsafe_from_address=acc)
    for i in range(count):  # small-loop(one zero pass over one accumulator, once per call or per refused round)
        p[i] = 0.0


def meta_vote_dispatch(glue: EntryRef, rows: VoteRows, members: List[VoteMember], kind: Int, soft: Bool, k: Int,
                       acc: Int, codes: Int, width: Int) raises -> Int:
    """The door's `_vote_dispatch`, unchanged: a transform block (`width` > 0) `vote_transform_run`; the
    regressor's average `vote_regress_run`; a classifier's codes (`codes` nonzero) `vote_codes_run`; else the
    soft probabilities `vote_soft_run`. Answers the RUN's refused member index (VOTE_ALL_ANSWERED: none)."""
    if width > 0:
        return vote_transform_run(glue, rows, members, k, soft, width, acc)
    if kind == META_VOTE_REGRESS:
        return vote_regress_run(glue, rows, members, acc)
    if codes != 0:
        return vote_codes_run(glue, rows, members, k, soft, acc, codes)
    return vote_soft_run(glue, rows, members, k, acc)
