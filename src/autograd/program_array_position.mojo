# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ARRAY POSITION of a training checkpoint (`ProgramArrayPosition`), moved UNCHANGED out of
autograd/program_training_checkpoint.mojo (which imports it back) by sub-lane split-stack-nn (round 3 untangle,
2026-12-08): the session state store (autograd/session_store.mojo) holds one per Program state without compiling the
checkpoint writer. The struct and its one comparison; the scaler state it carries (lane w1065) is a word of
autograd/amp_words.mojo, which the standalone GradScaler reads too."""
from autograd.amp_words import ProgramScalerState


struct ProgramArrayPosition(Copyable, Movable):
    """Lane driver-gaps: THE ARRAY POSITION (module note): where a fit on arrays stood when its periodic checkpoint
    was written (`present` False: an epoch boundary, every file before version 3). Lane w1065: `scaler` is the
    GradScaler's state at the same point, of a fit on arrays or on a source, at any boundary (its own `present`)."""
    var present: Bool
    var epoch: Int
    var batch: Int
    var rows: Int
    var batch_size: Int
    var shuffle: Bool
    var seed: UInt64
    var scaler: ProgramScalerState

    def __init__(out self):
        self.present = False
        self.epoch = 0
        self.batch = 0
        self.rows = 0
        self.batch_size = 0
        self.shuffle = False
        self.seed = 0
        self.scaler = ProgramScalerState()

    def refuse(self, rows: Int, batch_size: Int, shuffle: Bool, seed: UInt64, epoch: Int) raises:
        """The one comparison of a resumed fit on arrays against the saved position: the same rows, batch_size,
        shuffle and seed (the epoch's row order) and the restored optimizer at the saved schedule epoch."""
        if not self.present:
            return
        if rows != self.rows or batch_size != self.batch_size or shuffle != self.shuffle or seed != self.seed:
            raise Error("ValueError: Program.fit: the training checkpoint stands at batch " + String(self.batch)
                        + " of a fit on " + String(self.rows) + " rows with batch_size=" + String(self.batch_size)
                        + ", shuffle=" + String(self.shuffle) + " and seed=" + String(self.seed)
                        + "; continue it with the same rows, batch_size, shuffle and seed (another order would repeat "
                        + "or skip rows of the saved epoch)")
        if epoch != self.epoch:
            raise Error("ValueError: Program.fit: the training checkpoint stands in epoch " + String(self.epoch)
                        + " of its optimizer; fit with the optimizer Session.load_training returned")
