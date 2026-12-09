# SPDX-License-Identifier: Apache-2.0
"""THE CLASSIFIER PROGRAM RUN, HANDED OUT (lane untangle2-map, 2026-12-09; seam 502, core/seam_ids_map.mojo). In the
single library the function here is the run itself, inlined (@always_inline: one direct call of
x_prep/prep_classify_run.mojo `cls_borrowed_run_body`). A split build stages capi/split/front/x_prep/seam_cls_run.mojo
over this file: the same name, the run made by the prep unit (capi/split/unit_prep.mojo SPLIT_OP_SEAM), so a family
unit compiles none of it. Its own module (not x_prep/seam_prep.mojo): the members that call it are reached from that
seam's single form (x_prep/transport_device.mojo -> naive_bayes/seam_nb_publish.mojo), so living there would close an
import cycle.

The arguments are the addresses x_prep/cls_run_seam.mojo `cls_borrowed_run` takes of its own values (the borrowed
plan, program and sources, the caller's `kept` word, an empty Optional the answer is written into). Once per program
run; never per row."""
from x_prep.prep_classify_prog_run import ClsRunPlan, ClsProgram, ClsBorrowed, ClsBorrowedDone
from x_prep.prep_classify_run import cls_borrowed_run_body


@always_inline
def seam_cls_borrowed_run_at(plan: Int, program: Int, sources: Int, scope: Int, kept: Int, done: Int) raises:
    """x_prep/prep_classify_run.mojo `cls_borrowed_run_body`: one whole classifier program run."""
    MutPointer[Optional[ClsBorrowedDone], MutUntrackedOrigin](unsafe_from_address=done)[] = Optional[ClsBorrowedDone](
        cls_borrowed_run_body(
            MutPointer[ClsRunPlan, MutUntrackedOrigin](unsafe_from_address=plan)[],
            MutPointer[ClsProgram, MutUntrackedOrigin](unsafe_from_address=program)[],
            MutPointer[List[ClsBorrowed], MutUntrackedOrigin](unsafe_from_address=sources)[], scope,
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=kept)[]))
