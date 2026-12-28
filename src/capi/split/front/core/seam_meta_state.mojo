# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""core/seam_meta_state.mojo IN A SPLIT BUILD (lane split-seams-a, round 3, 2026-12-08; staged over it by
tools/ops/capi_split.py): the same names through the meta unit's entry (core/split_unit.mojo SPLIT_OP_SEAM;
capi/split/unit_meta.mojo answers with the direct call). A state's free asks core/par_twin_cache.mojo `par_twin_held`
first, so a process that never ran a parallel call never opens the meta unit at a free. Imports no META member.
(Lane w540-p4: the PARALLEL holders' attach seam is gone with the four holder classes, NO_DUPLICATES P4.)"""
from core.par_twin_cache import par_twin_held
from core.split_unit import split_unit_seam
from core.split_unit_names import SPLIT_UNIT_META
from core.seam_ids_a import SEAM_PAR_TWIN_RELEASE
from core.member_families import MEMBER_FAMILY_CAUSAL, MEMBER_FAMILY_LINEAR_EXT, MEMBER_FAMILY_GBDT


def seam_par_twin_release_handle(handle: Int):
    if not par_twin_held(handle):
        return  # no twin of this state: what `par_twin_release_handle` finds too, without the meta unit
    try:
        var addresses = List[Int]()
        var ints: List[Int] = [handle]
        _ = split_unit_seam(SPLIT_UNIT_META, SEAM_PAR_TWIN_RELEASE, addresses, ints^)
    except:
        pass  # never raises, as `par_twin_release_handle`


def seam_meta_publish_late(family: Int) raises:
    """The meta unit publishes Conformal's member entry at its HELLO, before any route or load of it: nothing here. A
    RANSACRegressor's nested regressor (lane w849) is reached from the linear unit, so the meta unit is opened now (the
    release of handle 0, which names no twin) and its HELLO publishes that entry too."""
    # (lane w1072) so are the estimator a boosting starts from, from the gbdt unit, and a DRLearner's final model and
    # featurizer (lane w1061), from the causal members' unit
    if family == MEMBER_FAMILY_LINEAR_EXT or family == MEMBER_FAMILY_GBDT or family == MEMBER_FAMILY_CAUSAL:
        var addresses = List[Int]()
        var ints: List[Int] = [0]
        _ = split_unit_seam(SPLIT_UNIT_META, SEAM_PAR_TWIN_RELEASE, addresses, ints^)


def seam_meta_publish_loads() raises:
    """Nothing here (lane w1072): a load opens the meta unit where it meets a class that holds an estimator
    (core/seam_meta.mojo `seam_meta_holders_open`), and no other load pays for it."""
    pass


def seam_meta_iterimp_publish() raises:
    """Nothing here (lane w42-compile-fix): the meta unit publishes the IterativeImputer per-step renew's entry
    (II_RENEW_LATE_KEY) at its HELLO, which an IterativeImputer's admission (made in that unit) always ran first."""
    pass
