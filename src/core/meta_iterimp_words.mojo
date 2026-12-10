# SPDX-License-Identifier: Apache-2.0
"""THE IterativeImputer STEPS' WORDS (audit verify-parts, 2026-12-09; lane untangle-front's OWED item 3): the type a
fitted IterativeImputer's steps are read into (`MetaIterImpSteps`), moved unchanged out of x_prep/meta_iterimp_owner.mojo,
which imports it back, so the shared digest (core/member_digest.mojo `_iterimp_steps`) reads the steps through a seam
(core/seam_verify.mojo `seam_meta_iterimp_steps`) without importing the family module. Words only: no model code."""
from core.member_abi import MemberPlan
from core.member_abi import MEMBER_I32  # audit layer-ens: `IterImpHeldStep`'s default code type


struct IterImpHeldStep(Copyable, Movable):
    """One fitted step of a supplied estimator for transform: feature `j`,
    its neighbour list `nbl`, and the HELD member state of the step's fitted
    estimator (`plan`, `state`: bindings/member_held_door.mojo, read once
    per transform by the door's UNPACK; the estimator owns it). A
    classifier step (set by the door after construction): its ascending
    class values `classes` (empty for a regressor) and the element type of
    its predicted codes `code_dtype`.

    Moved unchanged from x_prep/iterimp_run.mojo (audit layer-ens, 2026-12-10): the Ensemble member
    (ensemble/ensemble_member.mojo) and the IterativeImputer seam (ensemble/seam_meta_iterimp.mojo, its answer) name
    the type here, not the IterativeImputer run. A type only: no code but its initializer."""
    var j: Int
    var nbl: List[Int]
    var plan: MemberPlan
    var state: Int
    var classes: List[Float32]
    var code_dtype: Int

    def __init__(out self, j: Int, var nbl: List[Int], var plan: MemberPlan, state: Int):
        self.j = j
        self.nbl = nbl^
        self.plan = plan^
        self.state = state
        self.classes = List[Float32]()
        self.code_dtype = MEMBER_I32


struct MetaIterImpSteps(Movable):
    """A FITTED C IterativeImputer's imputation steps as the C attribute `imputation_sequence_` reads them (lane
    p3-e0b; core/meta_admit_result.mojo): whether a supplied estimator fitted them (`member`; the built-in Bayesian
    ridge keeps run words, no states), its plan and schema index, and per step the feature, its neighbours, its
    state (still OWNED by this state: a reader clones it) and a classifier step's classes. Copied once per read."""
    var member: Bool
    var plan: MemberPlan
    var index: Int
    var states: List[Int]
    var features: List[Int]
    var neighbors: List[List[Int]]
    var classes: List[List[Float32]]

    def __init__(out self):
        self.member = False
        self.plan = MemberPlan()
        self.index = -1
        self.states = List[Int]()
        self.features = List[Int]()
        self.neighbors = List[List[Int]]()
        self.classes = List[List[Float32]]()
