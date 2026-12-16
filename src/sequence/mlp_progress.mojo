# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The portable scalar part of an MLP optimizer checkpoint. Each field occupies one 64-bit word."""

from std.sys.info import size_of


@fieldwise_init
struct MLPProgress(ImplicitlyCopyable, Movable):
    var epochs: Int64
    var samples: Int64
    var no_improvement: Int64
    var seed: Int64
    var shuffle_rng: UInt64
    var rate: Float64
    var beta1_power: Float64
    var beta2_power: Float64
    var best: Float64

    def check_resume(self, batch_rows: Int, reported_epochs: Int, reported_samples: Int, losses: Int) raises:
        comptime assert size_of[MLPProgress]() == MLP_PROGRESS_WORDS * size_of[Int64](), "invalid MLP checkpoint layout"
        # The public counters and loss history are written from this same checkpoint.
        # Reserve space for the next epoch, batch, and the invscaling denominator.
        var epochs = Int(self.epochs)
        var samples = Int(self.samples)
        var no_improvement = Int(self.no_improvement)
        if (epochs < 1 or samples < epochs or no_improvement < 0 or no_improvement > epochs
            or epochs != reported_epochs or samples != reported_samples or epochs != losses
            or samples >= Int.MAX - batch_rows):
            raise Error("ValueError: invalid MLP optimizer checkpoint counters")


comptime MLP_PROGRESS_WORDS = 9
