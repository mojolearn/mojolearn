# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CLASSIFIER PROGRAM RUN, REACHED THROUGH THE PREP STACK (lane untangle2-map, 2026-12-09). The typed entry the
NaiveBayes / Discriminant members, the covariance functions and the RFE fit call once per program run: it hands its
own arguments by address to x_prep/seam_cls_run.mojo `seam_cls_borrowed_run_at` (seam 502), which runs
x_prep/prep_classify_run.mojo `cls_borrowed_run_body` (inlined in the single library; in a split build the prep unit
runs it), and returns the answer. The name and signature are the old `cls_borrowed_run`'s
(x_prep/prep_classify_prog_run.mojo before the run moved), so its callers only changed the module they import it from.

A leaf of the prep stack (tools/ops/layering.json): it imports the program model's leaf and the seam's single form.

COST (Care): once per program run (each member operation runs one to three programs; never per row): in the single
library one empty Optional, five address words and one move of the answer around the same inlined call; in a split
build one prep unit call with two small request lists. The program's own run (arena, copies, transport) is
unchanged."""
from x_prep.prep_classify_prog_run import ClsRunPlan, ClsProgram, ClsBorrowed, ClsBorrowedDone
from x_prep.seam_cls_run import seam_cls_borrowed_run_at


@always_inline  # audit untangle2-map B: no call frame of its own around the run (the seam's single form inlines too)
def cls_borrowed_run(plan: ClsRunPlan, program: ClsProgram, sources: List[ClsBorrowed], scope: Int,
                     mut kept: Int) raises -> ClsBorrowedDone:
    """x_prep/prep_classify_run.mojo `cls_borrowed_run_body` (its contract: `kept` written with the pin token the
    moment the scope's cache takes one, whether the run returns or raises; the run's failure raised in the door's
    words)."""
    var done = Optional[ClsBorrowedDone]()
    seam_cls_borrowed_run_at(Int(UnsafePointer(to=plan)), Int(UnsafePointer(to=program)),
                             Int(UnsafePointer(to=sources)), scope, Int(UnsafePointer(to=kept)),
                             Int(UnsafePointer(to=done)))
    _ = plan
    _ = program
    _ = sources
    return done.take()
