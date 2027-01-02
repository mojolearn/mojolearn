# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""mojolearn.AlternatingLeastSquares over LISTED entries: its fit of a sparse matrix and of ratings (feedback='explicit'), asked by the
estimator (decomposition/xdecomp_member.mojo `_fit_als_listed`) through recsys/seam_als.mojo once a fit. The matrix both ways
(recsys/matrix.mojo), the passes and the loss are als_fit's own (recsys/als_entry.mojo `AlsPasses`); what is the estimator's:

  THE WEIGHT of a stored number r is alpha r, without als_fit's 1 (x_decomp/als_cells.mojo ALS_WEIGHED), as in its dense fit, so a sparse
  matrix and the dense one of the same numbers are one problem with the same first rows. Ratings have the weight 1.
  THE LOSS is divided by what the pairs weigh in all.

OF FITTED FACTORS (`form`), by the exact least squares of a half-pass whatever the fit's use_cg was:
  ALS_USER  a row for each row of user_items, `users`, from the items' rows `items`
  ALS_ITEM  the same with the sides exchanged
  ALS_WHY   of the one row's score of `item` what each of its items adds (recsys/als_cells.mojo `AlsWhy`, by the same factor): the sum to
            `weight`, the `steps` largest to `losses`, their places, int32, to `loop_ns`

CARE: the matrix is read where it lies or goes up once; the first rows go up once; the host reads the factors and the losses at the end.
State: none."""
from cde.column import CdeArgs, CdeColumn, CdeHost, Words
from cde.column_device import CdeDevice
from cde.row_sums import fold_rows
from cde.run import copy_words
from core.device_write import DEVICE_ARRAY_BIT
from core.entry_table import entry_ref_call
from core.fit_loop_clock import fit_loop_start, fit_loop_stop
from core.fn_f5_shared import f5_ints, f5_words32
from core.member_dtypes import MEMBER_F32
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorCall
from recsys.als_cells import AlsWeights, TimesNumber
from recsys.als_entry import AlsAsk, AlsPasses, als_solved, als_why
from recsys.matrix import Interactions, RunHead
from recsys.run import Products, rs_fold_room, rs_number, rs_scratch
from recsys.words import A_MATRIX, A_TABLE, I_DTYPE, I_EXTENTS, RS_FN_ADDRESSES, RS_FN_INTS
from x_decomp.als_cells import ALS_RATED, ALS_WEIGHED, als_listed_words
from x_decomp.descriptor_schema import XD_DEV_TO_LENT
from x_decomp.seam_linalg import seam_xd_table

comptime _WHO = "mojolearn.AlternatingLeastSquares"
# (decomposition/xdecomp_member.mojo names the same numbers)
comptime ALS_FIT = 0
comptime ALS_USER = 1
comptime ALS_ITEM = 2
comptime ALS_WHY = 3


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
    var form: Int        # ALS_FIT, or what is made of fitted factors (module note): `items` the other side's, of `cols` rows
    var item: Int        # ALS_WHY: whose score


struct _Given(Movable):
    """What each form begins with: the products, the matrix with its numbers as the weights they say, and the settings."""
    var products: Products
    var m: Interactions
    var settings: AlsAsk

    def __init__[E: CdeColumn](out self, mut col: E, ask: AlsListed, name: String, who: String, both: Bool) raises:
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
        var head = RunHead(UInt64(0), ask.factors)
        head.a = ask.item
        var m = Interactions(f5_ints(Int(a.unsafe_ptr())), f5_ints(Int(q.unsafe_ptr())), A_MATRIX, name, who, both, head)
        if not ask.explicit and ask.alpha != 1.0 and m.entries > 0:
            var count = (2 if both else 1) * m.entries
            var scaled = CdeArgs()
            scaled.e = col.put([Float32(ask.alpha)])
            scaled.h = m.values
            col.cells[TimesNumber](count, 0, 0, scaled, count)
        self.products = products^
        self.m = m^
        self.settings = AlsAsk(ALS_RATED if ask.explicit else ALS_WEIGHED, reg)
        # (read by the two constructors alone: Products copies the table's entry, Interactions makes its own words; neither keeps an address of these)
        _ = len(q)
        _ = len(a)
        _ = table


def _again[E: CdeColumn](mut col: E, ask: AlsListed) raises:
    """ALS_USER, ALS_ITEM and ALS_WHY."""
    var items = ask.form == ALS_ITEM
    var who = String(_WHO) + (".explain" if ask.form == ALS_WHY else (".recalculate_item" if items else ".recalculate_user"))
    var given = _Given(col, ask, String("item_users") if items else String("user_items"), who, False)
    ref m = given.m
    var k = ask.factors
    var args = CdeArgs()
    args.b = col.lend(ask.items, m.cols * k, False)
    args.d = m.value(0)
    args.p = m.ints
    if not ask.explicit:
        args.c = col.rent(k * k)
        given.products.times(args.b, m.cols, args.b, m.cols, k, args.c, True)
    if ask.form != ALS_WHY:
        var made = col.answer(ask.users, m.rows * k, False)
        var room = rs_scratch(col, als_listed_words(k, 0), m.rows)
        given.products.least_squares(m, 0, given.settings.weights, args.b, args.c, made, k, 0, given.settings.reg, given.settings.alpha, room)
        col.land(made, ask.users, False)
        col.finish()
        als_solved(ask.users, m.rows * k, False, who)
        m.keep()
        return
    args.e = col.put([given.settings.reg, given.settings.alpha])
    var total = col.answer(ask.weight, 1, False)
    var listed = col.answer(ask.losses, ask.steps, False)
    var ids = col.rent_ints(ask.steps)
    als_why(col, args, given.settings, k, m, ask.steps, total, ids, listed)
    col.land(total, ask.weight, False)
    col.land(listed, ask.losses, False)
    var home = f5_words32(col.home_ints(ids))
    var to = f5_words32(ask.loop_ns)
    for t in range(ask.steps):  # small-loop(the N items asked for)
        to[unsafe_offset=t] = home[unsafe_offset=t]
    col.finish()
    als_solved(ask.weight, 1, False, who)
    m.keep()


def _fit[E: CdeColumn](mut col: E, ask: AlsListed) raises:
    var who = String(_WHO)
    var k = ask.factors
    var given = _Given(col, ask, String("user_items"), who, True)
    ref m = given.m
    ref products = given.products
    ref settings = given.settings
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
    """The fit, its answers written over the first rows, or the rows or the sum that `form` asks for (module note)."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var col = CdeHost()
        if ask.form == ALS_FIT:
            _fit(col, ask)
        else:
            _again(col, ask)
    else:
        var col = CdeDevice()
        if ask.form == ALS_FIT:
            _fit(col, ask)
        else:
            _again(col, ask)
