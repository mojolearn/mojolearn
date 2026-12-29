# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""criterion='absolute_error' ON THE RANDOM-FOREST LAYOUT, A GPU: RandomForestRegressor and the best-splitter
DecisionTreeRegressor. The GPU image's regressor fit (ensemble/mojolearn_rf_gpu_run.mojo `RfGpuForest.fit`) hands such
a request here; every other criterion's fit is untouched. The host column's twin is forest_absolute_rf_host.mojo.

WHAT IS THE LAYOUT'S OWN and is taken from it unchanged (the device forms of what the host twin takes): the upload and
the NaN scan, the flush of X, the forest's quantile table (`compute_quantiles`; `compute_quantiles_missing` for an X
with a NaN), each tree's rows by the forest's
sampler (`RowSampler`: the bootstrap, the weighted bootstrap, the rows of positive weight, or every row), the weights'
device scan. A row's bin a column is the index the forest's binned matrix holds, written a whole word a cell by this
grower's own launch (`abs_device_codes`: the forest's one-byte matrix stops at 256 bins; any n_bins is served here),
after which X leaves the device: the binned search reads the bins alone. The split search and the growth are the
absolute-error grower's (ensemble/forest_absolute_device.mojo). GPU only: the host reads back the quantile table (its
split values, bins x columns words, once a fit) and a few words a node a level.

No unsafe memory operation (audit w1048a: the pointer form of the forest's binning launch is gone with the launch)."""
from max.gpu.host import DeviceBuffer, DeviceContext
from core.fit_loop_clock import fit_loop_start, fit_loop_stop
from core.fold_x_device import fold_x_fill
from core.hostptr import f32_ptr
from core.neural_context import process_ctx
from core.transfer import TRANSFER_TIER_IDENTICAL, transfer_download_f32_list
from ensemble.decisiontree.batched_levelalgo.quantiles import QuantileResult, compute_quantiles
from ensemble.decisiontree.batched_levelalgo.quantiles_missing import compute_quantiles_missing
from ensemble.device_layout import device_has_nan_f32, upload_forest_x
from ensemble.device_missing import forest_refuse_infinity
from ensemble.forest_absolute_device import AbsDeviceFit, abs_device_codes, abs_device_flush
from ensemble.forest_absolute_export import forest_absolute_keep
from ensemble.forest_absolute_rf_host import (
    forest_absolute_constraints, forest_absolute_rf_missing, forest_absolute_rf_params,
)
from ensemble.forest_fit_request import ForestFitArgs, fit_loop_put
from ensemble.forest_inference_model import RF_CTX_SLOT
from ensemble.mojolearn_rf_run import rf_store_rows_x
from ensemble.randomforest import RowSampler, n_sampled_rows_for
from xtrees.common.weight_scan_device import device_scan_weights


#: the pinned stages of this fit's one float32 read-back (the quantile table), by tier (core/transfer.mojo `pool`)
comptime ABS_RF_POOL = ("MojolearnForestAbsoluteRfTransferStagesIdenticalV1" if TRANSFER_TIER_IDENTICAL
                        else "MojolearnForestAbsoluteRfTransferStagesFastV1")


def forest_absolute_rf_device[ROWS: Bool = False](args: ForestFitArgs, row_major: Bool) raises -> Int:
    """One absolute-error fit of the RF layout on the device; its export handle
    (ensemble/forest_absolute_export.mojo). ROWS (XF_FIT_ROWS, lane w1089c): `args.x` is the int64 row ids and
    `args.session` the slot of the whole X in the image's device store; the rows are taken there, no host X."""
    var params = forest_absolute_rf_params(args)
    var n_rows = params.n_rows
    var n_cols = params.n_cols
    var n_out = params.n_out
    var trees = params.trees
    var tree_start = params.tree_start
    var seed = params.seed
    var bootstrap = args.i(11) != 0
    comptime if ROWS:
        # a fit on rows of the image's device store: the row ids are host words, and so are y and the weights here
        if args.x <= 0 or args.y <= 0 or args.weights < 0:
            raise Error("rf_regressor_fit: criterion='absolute_error' on rows of the device store reads y and the "
                + "weights from the host")
    else:
        # (lane w1090d; y by audit w1090da) X, y and the weights may be hand-off slots' words (`upload_forest_x`,
        # `fold_x_fill`): the nodes' medians come home in their detail words, so no target is read on the host
        if args.x == 0 or (args.x < 0 and not row_major) or args.y == 0:
            raise Error("NotImplementedError: rf_regressor_fit: criterion='absolute_error' reads X by rows from a "
                + "device slot, or from the host")
    var ctx = process_ctx[RF_CTX_SLOT]()
    var dx: DeviceBuffer[DType.float32]
    comptime if ROWS:
        dx = rf_store_rows_x(ctx, args.session, args.x, n_rows, n_cols)
    else:
        dx = upload_forest_x(ctx, f32_ptr(args.x), n_rows, n_cols, row_major)
    if device_has_nan_f32(ctx, dx, n_rows * n_cols):
        # (lane w1101) a NaN is a missing value (was refused here); an infinity beside it is refused
        forest_refuse_infinity(ctx, dx, n_rows * n_cols)
        forest_absolute_rf_missing(args, params)
    var bins = params.bmax
    abs_device_flush(ctx, dx, n_rows * n_cols)
    # the forest's quantile table and bins, once (the forest's own launches)
    var qr: QuantileResult
    if params.missing:
        qr = compute_quantiles_missing(ctx, dx, bins, n_rows, n_cols, 4, seed, False)
    else:
        qr = compute_quantiles(ctx, dx, bins, n_rows, n_cols, 4, seed, False)
    # a row's bin a column, a whole word a cell (any n_bins), by this grower's own launch: the index the forest's
    # binned matrix holds (`abs_bin_of`: the forest's lower bound, clamped to the column's last bin)
    var codes = ctx.enqueue_create_buffer[DType.int32](n_rows * n_cols)
    abs_device_codes(ctx, dx, qr.quantiles_array, qr.n_bins_array, codes, n_rows, n_cols, bins, params.missing)
    # the split values come home once a fit (bins x columns words; the wait inside ends the launches above)
    var quantiles = transfer_download_f32_list[ABS_RF_POOL](ctx, qr.quantiles_array, n_cols * bins)
    var dy = ctx.enqueue_create_buffer[DType.float32](n_rows * n_out)
    fold_x_fill(ctx, dy, args.y, n_rows * n_out)
    var has_weights = args.weights != 0
    var dw = ctx.enqueue_create_buffer[DType.float32](n_rows if has_weights else 1)
    if has_weights:
        fold_x_fill(ctx, dw, args.weights, n_rows)
    ctx.synchronize()
    _ = dx^  # X leaves the device here: its bins are written and the search reads them alone
    if has_weights:
        var scan = device_scan_weights(ctx, dw, n_rows)
        if scan.bad:
            raise Error("sample weights must be finite and nonnegative")
        if scan.total <= 0:
            raise Error("sample weights must have positive total")
        if scan.all_unit:
            has_weights = False  # all-unit weights fit unweighted, as every forest fit
    var sampled = n_sampled_rows_for(bootstrap, Float32(args.f(12)), n_rows)
    if sampled <= 0:
        raise Error("max_samples " + String(args.f(12)) + " x n_rows " + String(n_rows) + " rounds to "
            + String(sampled) + " sampled rows; a tree needs at least one")
    var sampler = RowSampler(ctx, bootstrap, seed, n_rows, sampled, has_weights, 0, n_slots=1, sort_rows=False)
    if has_weights:
        sampler.prepare_weights(ctx, dw)
        if not bootstrap:
            sampled = sampler.n_selected  # the rows of positive weight
            if sampled <= 0:
                raise Error("sample_weight values must contain at least one positive value")
    params.weighted = has_weights and not bootstrap
    params.sampled = sampled
    # the bins of a column, taken out of the quantile result (the launches above are done)
    var nbins = ctx.enqueue_create_buffer[DType.int32](1)
    swap(nbins, qr.n_bins_array)
    var no_x = ctx.enqueue_create_buffer[DType.float32](1)
    var fit = AbsDeviceFit(ctx, params^, dy^, dw, codes^, no_x^, nbins^, quantiles^, bins,
                           forest_absolute_constraints(args, n_cols, n_out))
    var loop_start = fit_loop_start()
    var done = 0
    while done < trees:  # driver-loop: over the groups of trees
        var group = min(fit.group_trees(), trees - done)
        fit.begin_group(ctx, done, group)
        for t in range(group):  # driver-loop: over the group's trees (a draw launch and a copy launch each)
            sampler.sample(ctx, Int32(tree_start + done + t), 0)
            fit.take_rows(ctx, t, sampler.selected_rows_[0])
        fit.grow_group(ctx)
        done += group
    ctx.synchronize()
    fit_loop_put(args.loop, fit_loop_stop(loop_start, trees))
    var forest = fit.finish()
    forest.meta = [Int64(trees), Int64(n_out), Int64(0)]
    _ = sampler^
    _ = fit^
    _ = dw^
    _ = qr^
    return forest_absolute_keep(forest^, args, n_cols)
