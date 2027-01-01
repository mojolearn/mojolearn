# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CONFORMAL CLASSES' HELD ESTIMATORS AS A RESULT (leftovers 2026-12-07; misc-a2 W-META-ATTR): estimator_ and
estimators_ of SplitConformalRegressor / SplitConformalClassifier / CrossConformalRegressor /
ConformalizedQuantileRegressor, read through `mojolearn_estimator_result` in the form decision (d) built for
best_estimator_: each value a NEW fitted state the caller owns (free it with mojolearn_member_free), a copy of the
model the conformal state holds (core/meta_admit_result.mojo `meta_fitted_clone`: made by name from the held state's
record, its fitted blocks copied once). The member exports the held models as int64 [family, C handle] pairs
(core/conformal_member.mojo CONF_BLOCK_ESTIMATOR = FAMILY + 2, CONF_BLOCK_ESTIMATORS = FAMILY + 3, m x 2). Fields:
`<name>` int64 (estimator_ rank 0, estimators_ rank 1, one per held model) and "family" (the same rank).

Python answers the held object itself; a C caller gets a copy it owns, as best_estimator_ (the held model stays the
conformal state's, freed with it). A refusal part-way frees the copies already made. Once per read: one export, one
copy per held model (no loop of the product)."""

from core.abi.abi_core import MemberCall, MemberPlan, member_call, MEMBER_OP_EXPORT, MEMBER_BLOCK_FAMILY
from core.member_dtypes import MEMBER_I64
from core.member_state_entry import member_state_find
from core.member_state_mint import member_state_free
from core.seam_meta import seam_meta_fitted_clone  # lane split-build round 3 (seams-a WIRING D)
from core.result_store import ResultArray
# conformal_held_names moved unchanged to core/seam_front_words.mojo (lane untangle-front, 2026-12-09: the C root asks
# it before calling this module through core/seam_capi_results.mojo); imported back.
from core.seam_front_words import conformal_held_names

comptime _HELD_ONE = MEMBER_BLOCK_FAMILY + 2   # core/conformal_member.mojo CONF_BLOCK_ESTIMATOR
comptime _HELD_LIST = MEMBER_BLOCK_FAMILY + 3  # core/conformal_member.mojo CONF_BLOCK_ESTIMATORS
comptime _HELD_RESIDUAL = MEMBER_BLOCK_FAMILY + 12  # core/conformal_member.mojo CONF_BLOCK_RESIDUAL


def _i64_field(var name: String, values: List[Int64], rank: Int) -> ResultArray:
    var data = List[UInt8](length=8 * len(values), fill=UInt8(0))
    var words = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(data.unsafe_ptr()))
    for k in range(len(values)):  # small-loop(the held models of one read: one, three or the folds)
        words[unsafe_offset=k] = values[k]
    return ResultArray(name^, MEMBER_I64, rank, len(values), 0, data^)


def conformal_held_result(plan: MemberPlan, state: Int, name: String) raises -> List[ResultArray]:
    """estimator_ / estimators_ of the conformal `state` as a RESULT of fitted copies the caller owns (module note).
    The member refuses an attribute the class or the fit does not have in Python's AttributeError words."""
    var export = MemberCall(plan.route, state)
    var listed = name == "estimators_"
    export.block = _HELD_LIST if listed else (_HELD_RESIDUAL if name == "residual_estimator_" else _HELD_ONE)
    _ = member_call(plan.member, MEMBER_OP_EXPORT, export)
    var view = export.dst
    if view.dtype != MEMBER_I64 or view.cols != 2 or view.rows < 1:
        raise Error("RuntimeError: mojolearn core: the conformal member exports no [family, handle] pairs for " + name)
    var pairs = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=view.data + view.offset * view.stride * 8)
    var count = view.rows
    # the held handles read out before any copy is made (a copy runs the member again, which rewrites its pair words)
    var held = List[Int](capacity=count)
    for i in range(count):  # small-loop(the held models: one, three or the folds)
        held.append(Int(pairs[unsafe_offset=2 * i + 1]))
    var handles = List[Int64]()
    var families = List[Int64]()
    try:
        for i in range(count):  # small-loop(the held models: one copy each, once per read)
            var src = member_state_find(held[i])
            # (lane w62a-audit: the held model's fitted shape, kept by a META copy: it answers n_features_in_)
            var copy = seam_meta_fitted_clone(src[].record.index, src[].record.keys, src[].record.values, src[].plan,
                                         src[].state, src[].record.labels, src[].record.fitted_shape,
                                         src[].record.y_dtype)
            handles.append(Int64(copy))
            families.append(Int64(src[].plan.family))
    except error:
        for k in range(len(handles)):  # small-loop(the copies made before the refusal)
            try:
                member_state_free(Int(families[k]), Int(handles[k]))
            except:
                pass  # the first refusal is the one reported
        raise error^
    var arrays = List[ResultArray]()
    arrays.append(_i64_field(name.copy(), handles, 1 if listed else 0))
    arrays.append(_i64_field(String("family"), families, 1 if listed else 0))
    return arrays^
