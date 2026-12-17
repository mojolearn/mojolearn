# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RFE FIT'S REQUEST AND RESULT TYPES (lane seams, 2026-12-10): `RfeFitPlan` and `RfeFitResult`, moved UNCHANGED out
of x_prep/prep_select_run.mojo (which imports them back), so the META member's RFE kind (ensemble/ensemble_member.mojo
`_fit_rfe`) builds the request and reads the result without importing the RFE RUN: it runs the fit through the prep
stack's seam (x_prep/seam_select_run.mojo). Pure types: fields and initializers only; imports only the floor and the
prep leaf x_prep/prep_classify_prog_run.mojo (`ClsRunPlan`)."""
from core.member_abi import MemberPlan
from core.member_set_run import MemberFitExtras
from x_prep.prep_classify_prog_run import ClsRunPlan


struct RfeFitPlan(Movable):
    """RFE.fit's typed request. `member`: the rounds' member plan (the importance word set by the
    admission, `importance_word`); `run`: the selected x_prep image of the rounds' programs, `work_on` its
    `work` switch, read once at UNPACK; `x`: n x d float32 host rows; `y`: n target words (`y_dtype`:
    MEMBER_I32 class codes of `member.classes` classes, or MEMBER_F32 values); `nsel` / `step` the resolved
    counts (`rfe_select_count`, `rfe_step_count`); `block` / `squared` the importance source
    (`rfe_member_source`); `refusal` non-empty: the words the first round raises before it fits;
    `extras` the fit's extra inputs (sample weights, a held-out set); `hops` a dotted getter's forwarded-export
    words (`rfe_member_importances`; empty: the member's own block). `scope` / `pin`: the caller's
    resident scope word (negative: none) and X's pin token (0: none); `kept_at`: the address of the
    caller's Int the run writes the pin token into the moment a scope's cache takes it (0: none)."""
    var member: MemberPlan
    var run: ClsRunPlan
    var work_on: Bool
    var x: Int
    var n: Int
    var d: Int
    var y: Int
    var y_dtype: Int
    var nsel: Int
    var step: Int
    var block: Int
    var squared: Bool
    var importance_word: Bool
    var refusal: String
    var extras: MemberFitExtras
    var hops: List[Float64]
    var scope: Int
    var pin: Int
    var kept_at: Int
    # THE DEVICE ROWS ROUTE (lane mf-rfe6): `x_index` nonzero: X is a fold's rows, the n int64 row numbers at
    # `x_index` of the base at `x` (`x_base_words` float32 words, d per row), gathered on the device by each
    # round's program (`rfe_rows_gather`: the door's DeviceRows route, the same programs and gather); `pin`
    # then pins the base.
    var x_index: Int
    var x_base_words: Int
    # THE SEED OF EVERY NESTED FIT (core/seed_fit_words.mojo THE RULE): round r fits `seeded[r]` (`member` with that
    # fit's seed words), the final fit `seeded[rounds]` (empty: an estimator given no stream, every fit `member`)
    var seeded: List[MemberPlan]

    def __init__(out self, var member: MemberPlan, run: ClsRunPlan, work_on: Bool, x: Int, n: Int, d: Int,
                 y: Int, y_dtype: Int):
        self.member = member^
        self.run = run
        self.work_on = work_on
        self.x = x
        self.n = n
        self.d = d
        self.y = y
        self.y_dtype = y_dtype
        self.nsel = 1
        self.step = 1
        self.block = 0
        self.squared = False
        self.importance_word = False
        self.refusal = String("")
        self.extras = MemberFitExtras()
        self.hops = List[Float64]()
        self.scope = -1
        self.pin = 0
        self.kept_at = 0
        self.x_index = 0
        self.x_base_words = 0
        self.seeded = List[MemberPlan]()


struct RfeFitResult(Movable):
    """What RFE.fit publishes, typed: the float32 support (1.0 kept) and ranking words (d each), the kept
    column ids (`selected` of them, in column order), the final estimator's plan (`rfe_final_plan`) and its
    fitted state (OWNED by the caller, which packs or keeps it and frees it; it owns its fit rows), and the
    fit notices of every member fit in fit order (each round's, then the final's)."""
    var support: List[Float32]
    var ranking: List[Float32]
    var columns: List[Int32]
    var selected: Int
    var final_plan: MemberPlan
    var final_state: Int
    var notices: List[List[Float64]]

    def __init__(out self):
        self.support = List[Float32]()
        self.ranking = List[Float32]()
        self.columns = List[Int32]()
        self.selected = 0
        self.final_plan = MemberPlan()
        self.final_state = 0
        self.notices = List[List[Float64]]()
