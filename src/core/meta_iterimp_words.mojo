# SPDX-License-Identifier: Apache-2.0
"""THE IterativeImputer STEPS' WORDS (audit verify-parts, 2026-12-09; lane untangle-front's OWED item 3): the type a
fitted IterativeImputer's steps are read into (`MetaIterImpSteps`), moved unchanged out of x_prep/meta_iterimp_owner.mojo,
which imports it back, so the shared digest (core/member_digest.mojo `_iterimp_steps`) reads the steps through a seam
(core/seam_verify.mojo `seam_meta_iterimp_steps`) without importing the family module. Words only: no model code."""
from core.member_abi import MemberPlan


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
