# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE EPOCH MONITOR: per-epoch validation, the best epoch and early stopping, one block for every training loop
(lane rnn-parity, Andrew 2026-11-25: "per-epoch validation, best-epoch restore and early stopping in the GENERIC
training loop, so Sequential, MLP, CNN, transformer and recurrent models all get it").

The decision is scikit-learn's and Keras's, in Mojo (AGENTS.md "No Python in the runtime"): after each epoch the
loop hands the monitored loss (the validation loss, or the training loss without validation data) to `observe`.
An epoch improves when its loss is below the best so far; it resets the stall count when it is below best - tol
(scikit-learn's MLP rule `loss > best - tol` counts a stall); training stops once `n_iter_no_change` epochs in a
row have stalled (0: never). The caller keeps the best epoch's parameters (and optimizer state) when `observe`
says it improved and restores them at the end when asked. Host scalars only: the loop reads the one monitored
word per epoch (one download) and nothing else.

Users: sequence/recurrent.mojo rnn_fit (the recurrent estimators) and autograd/model.mojo model_fit_state (the
generic loop of Sequential: MLP, CNN, transformer and recurrent layers; lane rnn-parity-c). The generic loop carries
the best loss and the stall count across a resumed fit in its state words (FS_BEST, FS_STALL): `EpochMonitor.resumed`
starts the block from them and the loop writes `best` and `stall` back, so the words mean what they meant.

The finite range is the monitored loss's own (lane wide-left, 2026-12-08): the float32 loops refuse a loss above
float32's largest value, as before; a float64 model's loop (sequence/seq_wide.mojo, `EpochMonitor.float64`) accepts
every finite binary64 loss and starts its best at +inf. The float32 path pays the same one compare an epoch (a field
read in place of a literal).
"""

from std.math import inf

# float32's largest finite value, widened: the float32 loops' range of a finite monitored loss
comptime F32_LOSS_LIMIT = Float64(3.4028234663852886e38)
# binary64's largest finite value: a float64 model's range
comptime F64_LOSS_LIMIT = Float64(1.7976931348623157e308)


struct EpochMonitor(ImplicitlyCopyable, Movable):
    var tol: Float64
    var patience: Int
    var best: Float64
    var best_epoch: Int
    var stall: Int
    var limit: Float64  # the largest finite monitored loss (float32's, or binary64's for a float64 model)
    var top: Float64    # the best loss before any epoch (restart puts it back)

    def __init__(out self, tol: Float64, patience: Int):
        """`patience` is n_iter_no_change (0: train every epoch), `tol` the improvement that resets the stall."""
        self.tol = tol
        self.patience = patience
        self.best = Float64(1.0e308)
        self.best_epoch = 0
        self.stall = 0
        self.limit = F32_LOSS_LIMIT
        self.top = Float64(1.0e308)

    @staticmethod
    def float64(tol: Float64, patience: Int) -> Self:
        """The monitor of a float64 model's loop: every finite binary64 loss is accepted (a loss above float32's
        largest value is finite in float64), and the best starts at +inf so any finite loss improves on it."""
        var m = Self(tol, patience)
        m.limit = F64_LOSS_LIMIT
        m.top = inf[DType.float64]()
        m.best = m.top
        return m

    @staticmethod
    def resumed(tol: Float64, patience: Int, best: Float64, stall: Int) -> Self:
        """The monitor of a resumed fit: the best loss and the stall count an earlier fit left (the generic loop's
        FS_BEST and FS_STALL words). The best epoch counts this call's epochs only: 0 until one improves."""
        var m = Self(tol, patience)
        m.best = best
        m.stall = stall
        return m

    def restart(mut self):
        """Forget the best loss and the stall count (a fit call that monitors validation data starts afresh)."""
        self.best = self.top
        self.best_epoch = 0
        self.stall = 0

    def observe(mut self, value: Float64, epoch: Int) raises -> Bool:
        """Record the monitored loss of `epoch` (one-based); True when it is the best so far (the caller then
        keeps this epoch's parameters). Refuses a loss that is not finite in the model's precision."""
        if value != value or abs(value) > self.limit:
            raise Error("ValueError: fit: the monitored loss is not finite")
        if value > self.best - self.tol:
            self.stall += 1
        else:
            self.stall = 0
        if value < self.best:
            self.best = value
            self.best_epoch = epoch
            return True
        return False

    def stop(self) -> Bool:
        """True once n_iter_no_change epochs in a row have stalled."""
        return self.patience > 0 and self.stall >= self.patience
