# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""mojolearn.AlternatingLeastSquares over LISTED entries: its fit of a sparse matrix and of ratings (feedback='explicit'), asked by the
estimator (decomposition/xdecomp_member.mojo `_fit_als_listed`) through recsys/seam_als.mojo once a fit. The matrix both ways
(recsys/matrix.mojo), the passes and the loss are als_fit's own (recsys/als_entry.mojo `AlsPasses`); what is the estimator's:

  THE WEIGHT of a stored number r is alpha r, without als_fit's 1 (x_decomp/als_cells.mojo ALS_WEIGHED), as in its dense fit, so a sparse
  matrix and the dense one of the same numbers are one problem with the same first rows. Ratings have the weight 1.
  THE LOSS is divided by what the pairs weigh in all.

CARE: the matrix is read where it lies or goes up once; the first rows go up once; the host reads the factors and the losses at the end.
State: none."""
from cde.column import CdeArgs, CdeColumn, CdeHost, Words
from cde.column_device import CdeDevice
from cde.run import copy_words, fold_rows
from core.device_write import DEVICE_ARRAY_BIT
from core.entry_table import entry_ref_call
from core.fit_loop_clock import fit_loop_start, fit_loop_stop
from core.fn_f5_shared import f5_ints
from core.member_dtypes import MEMBER_F32
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorCall
from recsys.als_cells import AlsWeights, TimesNumber
from recsys.als_entry import AlsAsk, AlsPasses, als_solved
from recsys.matrix import Interactions, RunHead
from recsys.run import Products, rs_fold_room, rs_number
from recsys.words import A_MATRIX, A_TABLE, I_DTYPE, I_EXTENTS, RS_FN_ADDRESSES, RS_FN_INTS
from x_decomp.als_cells import ALS_RATED, ALS_WEIGHED
from x_decomp.descriptor_schema import XD_DEV_TO_LENT
from x_decomp.seam_linalg import seam_xd_table

comptime _WHO = "mojolearn.AlternatingLeastSquares"


@fieldwise_init
struct AlsListed(ImplicitlyCopyable, Movable):
    """What the estimator asks: the addresses of the matrix (dense float32, or a sparse descriptor, as `dtype` says) and of host words that it holds
    past the call."""

    var x: Int
    var pool: Int        # a dense matrix in x_decomp's pool, by its id, in the place of x; -1: none
    var dtype: Int
    var rows: Int
    var cols: Int
    var users: Int       # rows x factors float32: the first rows, then the answer
    var items: Int       # cols x factors float32, the same
    var losses: Int      # `passes` float32, 0: not asked
    var weight: Int      # one float32: what the pairs weigh in all, where the losses are asked
    var loop_ns: Int     # one Int
    var factors: Int
    var passes: Int
    var steps: Int       # of conjugate gradients, 0: the exact solve
    var explicit: Bool
    var alpha: Float64
    var reg: Float64


def _fit[E: CdeColumn](mut col: E, ask: AlsListed) raises:
    var who = String(_WHO)
    var k = ask.factors
    var reg = rs_number(ask.reg, String("regularization"), who)
    var q = List[Int](length=RS_FN_INTS, fill=0)
    q[A_MATRIX] = 2
    q[I_EXTENTS + 8 * A_MATRIX] = ask.rows
    q[I_EXTENTS + 8 * A_MATRIX + 1] = ask.cols
    q[I_DTYPE + A_MATRIX] = ask.dtype
    var table: NativeDescriptorCall = seam_xd_table()
    var a = List[Int](length=RS_FN_ADDRESSES, fill=0)
    a[A_MATRIX] = ask.x
    a[A_TABLE] = Int(Pointer(to=table))
    var products = Products(f5_ints(Int(a.unsafe_ptr())))
    if ask.pool >= 0:  # (on a device: one copy there, on the queue that the launches below run on)
        var lent = col.rent(ask.rows * ask.cols)
        var copied: List[Int] = [ask.pool, lent.at, lent.count]
        _ = entry_ref_call(products.entry, XD_DEV_TO_LENT, List[Int](), copied, List[Float64]())
        a[A_MATRIX] = lent.at
        q[I_DTYPE + A_MATRIX] = MEMBER_F32 | DEVICE_ARRAY_BIT
    var m = Interactions(f5_ints(Int(a.unsafe_ptr())), f5_ints(Int(q.unsafe_ptr())), A_MATRIX, String("user_items"), who, True,
                         RunHead(UInt64(0), k))
    _ = len(q)  # read through their addresses by the two above
    _ = len(a)
    _ = table
    var weights = ALS_RATED if ask.explicit else ALS_WEIGHED
    if not ask.explicit and ask.alpha != 1.0 and m.entries > 0:
        var scaled = CdeArgs()
        scaled.e = col.put([Float32(ask.alpha)])
        scaled.h = m.values
        col.cells[TimesNumber](2 * m.entries, 0, 0, scaled, 2 * m.entries)
    var settings = AlsAsk(weights, reg)
    var users = col.answer(ask.users, m.rows * k, False)
    var items = col.answer(ask.items, m.cols * k, False)
    var first_users = col.lend(ask.users, m.rows * k, False)
    var first_items = col.lend(ask.items, m.cols * k, False)
    copy_words(col, first_users, users)
    copy_words(col, first_items, items)
    var told = ask.losses != 0 and ask.passes > 0
    var losses = Words()
    if told:
        losses = col.answer(ask.losses, ask.passes, False)
    var run = AlsPasses(col, m, settings, users, items, k, ask.steps, told)
    if told:
        var weighed = CdeArgs()
        weighed.d = m.value(0)
        weighed.e = run.judged.e
        weighed.h = col.rent(m.rows)
        weighed.p = m.ints
        if ask.explicit:
            col.cells[AlsWeights[ALS_RATED]](m.rows, 0, 0, weighed, m.entries + m.rows)
        else:
            col.cells[AlsWeights[ALS_WEIGHED]](m.rows, 0, 0, weighed, m.entries + m.rows)
        var total = col.answer(ask.weight, 1, False)
        var fold = rs_fold_room(col, m.rows)
        fold_rows(col, weighed.h, m.rows, 1, total, fold)
        col.land(total, ask.weight, False)
    var nothing = col.put_ints([0])
    _ = col.home_ints(nothing)  # waits: what stands before the clock is done
    var started = fit_loop_start()
    run.go(col, products, m, settings, ask.passes, losses)
    _ = col.home_ints(nothing)  # waits: the last pass is done
    f5_ints(ask.loop_ns)[unsafe_offset=0] = fit_loop_stop(started, ask.passes).loop_ns
    col.land(users, ask.users, False)
    col.land(items, ask.items, False)
    if told:
        col.land(losses, ask.losses, False)
    col.finish()
    als_solved(ask.users, m.rows * k, False, who)
    als_solved(ask.items, m.cols * k, False, who)
    m.keep()


def als_estimator_fit(ask: AlsListed) raises:
    """The fit, its answers written over the first rows (module note)."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var col = CdeHost()
        _fit(col, ask)
    else:
        var col = CdeDevice()
        _fit(col, ask)
