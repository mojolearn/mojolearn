# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ARRAY POSITION of a training checkpoint (`ProgramArrayPosition`), moved UNCHANGED out of
autograd/program_training_checkpoint.mojo (which imports it back) by sub-lane split-stack-nn (round 3 untangle,
2026-12-08): the session state store (autograd/session_store.mojo) holds one per Program state without compiling the
checkpoint writer. A LEAF: the struct and its one comparison; lane w1065: and THE SCALER STATE it carries."""


struct ProgramScalerState(ImplicitlyCopyable, Movable):
    """Lane w1065: THE SCALER STATE of a training checkpoint: what torch.amp.GradScaler's state_dict holds (the scale,
    the two factors, the interval and the growth count) and the skipped steps, which the dropout keys of a continued
    fit count (autograd/program_runtime.mojo `_FitScaler`). `present` False: the fit had no enabled scaler."""
    var present: Bool
    var scale: Float32
    var growth_factor: Float32
    var backoff_factor: Float32
    var growth_interval: Int
    var tracker: Int
    var skipped: Int

    def __init__(out self):
        self.present = False
        self.scale = Float32(1.0)
        self.growth_factor = Float32(2.0)
        self.backoff_factor = Float32(0.5)
        self.growth_interval = 1
        self.tracker = 0
        self.skipped = 0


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
