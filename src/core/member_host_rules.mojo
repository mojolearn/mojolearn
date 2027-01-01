# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""SMALL RULES OF THE HOST DOOR THAT ITS CALLERS READ WITHOUT ITS BODIES (audit w1185a, 2026-12-30): the record of a state
not made by name (its mask, its words of what it reads from slots, its class name, the front's entry for its later
calls), whether a RESULT fit runs on an unfitted twin, and the aux copy of a construction that is not minted by the
door. One capability call, a few compares and one copy; they read the construction half (core/member_host_make.mojo,
core/member_host_surface.mojo) and nothing of the door.

`member_host_record` is here and not behind the front's entry (core/host_door_words.mojo): it MAKES the record that
carries that entry, in whichever library constructs the state, and a C caller that made no handshake may construct
before the entry is published."""
from core.host_door_ref import host_door_ref
from core.abi.abi_core import MEMBER_OP_SCORE_SAMPLES, MemberPlan
from core.member_families import MEMBER_FAMILY_TREE
from core.member_host_make import _aux_copy, member_host_said
from core.member_host_surface import member_host_estimator
from core.member_schema import SchemaPacked
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_types import SchemaEstimator


def member_host_record(plan: MemberPlan, state: Int) raises -> MemberSchemaRecord:
    """The record of a state NOT made by name (lane CAPI-STATE): no schema estimator (index and kind -1), its
    kind-exact capability mask (one metadata call) and its public class name by the mask's rule. A refusal raises
    the member's words; the caller frees the NEW state. Once per construction."""
    var record = MemberSchemaRecord()
    var reads = 0
    record.mask = member_host_said(plan, state, reads)
    record.reads = reads
    record.door = host_door_ref()  # (core/host_door_words.mojo RESOLVED ONCE; nothing in the single library)
    record.name = member_host_estimator(plan.family, record.mask)
    return record^


def member_host_fit_on_twin(plan: MemberPlan, fit_output: Int) -> Bool:
    """(lane w707a) Whether a RESULT fit runs on an unfitted TWIN and leaves the state as it was: the decision trees'
    `cost_complexity_pruning_path` (core/schema/tree.json, fit_output SCORE_SAMPLES, which no fit of the family writes),
    scikit-learn's `clone(self).set_params(ccp_alpha=0.0).fit(X, y, sample_weight)`. Two compares per RESULT fit."""
    return plan.family == MEMBER_FAMILY_TREE and fit_output == MEMBER_OP_SCORE_SAMPLES


def member_host_aux_admit(e: SchemaEstimator, packed: SchemaPacked, mut aux: List[Float32],
                          mut parts: List[Int]) raises:
    """THE AUX COPY of a construction that is not minted here (lane nested-meta P3 a3: a META's schema-default nested
    estimator, a search's candidate): the same float32 copy as `_new_made` makes for a state by name (one body:
    `_aux_copy`). Once per such clone."""
    if len(packed.aux) == 0:
        return
    if not e.aux_lent:
        # (no class: tools/ops/gen_member_schema.py refuses such a schema)
        raise Error("mojolearn: internal error (please report it): " + e.name + "'s member reads no array parameter")
    _aux_copy(packed, aux, parts)
