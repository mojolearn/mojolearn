# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE METHODS AS TABLES, so that one step body and one backward body run them all (sde/step_body.mojo). A method is a row of
stages, each an evaluation of the drift f or of the diffusion g at time t + c h and at a state

    X_s = y + sum over the earlier drift stages r of a h F_r + sum over the earlier diffusion stages r of G_r . v_r

and the step's end is the same sum over all of them, with v = b0 dW + b1 U / h + b2 sqrt(h) + b3 I11 / sqrt(h) + b4 I111 / h for each
channel (sde/words.mojo SD_PARTS): U the path's integral over the step, I11 = (dW^2 - h) / 2, I111 = (dW^3 - 3 h dW) / 6. A drift
stage's coefficient a is the first of its five.

    euler       F, G at y; y + h F + G dW                                              (Maruyama 1955)
    milstein    euler's table; the step body adds the derivative of g along g         (Milstein 1974)
    euler_heun  G at y, then at y + G dW: y + h F + (G + G') dW / 2
    heun        F, G at y, then at y + h F + G dW: the means of both
    midpoint    F, G at y, then at t + h / 2 and y + h F / 2 + G dW / 2: y + h F' + G' dW
    srk         strong order 1.5: SRA1 for additive noise, SRI1W1 for diagonal and scalar noise
                (A. Roessler, SIAM J. Numer. Anal. 48 (2010) 922; the order conditions worked in docs/families/sde.md)
The first three are P. Kloeden and E. Platen, Numerical Solution of Stochastic Differential Equations (1992), chapters 4, 10 and 11.

THE WORDS: a stage is [kind, c, then five coefficients for each of the table's stages (those not earlier are 0)], and after
the stages stand the step's own five for each. Written on the host once a call; float32."""
from sde.words import SD_PARTS

comptime SDE_EULER = 0
comptime SDE_MILSTEIN = 1
comptime SDE_SRK = 2
comptime SDE_MIDPOINT = 3
comptime SDE_HEUN = 4
comptime SDE_EULER_HEUN = 5

comptime STAGE_F = Float32(0)
comptime STAGE_G = Float32(1)
#: a stage's words before its coefficients
comptime STAGE_HEAD = 2

#: the parts by name
comptime _DW = 0
comptime _AREA = 1
comptime _ROOT = 2
comptime _TWICE = 3
comptime _THRICE = 4


@always_inline
def stage_words(stages: Int) -> Int:
    """The words of one stage's row."""
    return STAGE_HEAD + stages * SD_PARTS


struct SdeTable(Movable):
    """A method's table being written."""

    var stages: Int
    var words: List[Float32]

    def __init__(out self, kinds: List[Float32], times: List[Float32]):
        self.stages = len(kinds)
        self.words = List[Float32](length=self.stages * stage_words(self.stages) + self.stages * SD_PARTS, fill=Float32(0))
        for s in range(self.stages):  # small-loop(the stages)
            self.words[s * stage_words(self.stages)] = kinds[s]
            self.words[s * stage_words(self.stages) + 1] = times[s]

    def reads(mut self, s: Int, r: Int, part: Int, value: Float32):
        """Stage `s` (the count of the stages: the step's end) takes stage `r`'s values times `value` of `part`."""
        var row = s * stage_words(self.stages) + (STAGE_HEAD if s < self.stages else 0)
        self.words[row + r * SD_PARTS + part] = value


def _pair_table(late: Float32) -> SdeTable:
    """F, G at (t, y), then both at t + late h."""
    return SdeTable([STAGE_F, STAGE_G, STAGE_F, STAGE_G], [Float32(0), Float32(0), late, late])


def sde_table(method: Int, additive: Bool) -> SdeTable:
    """The table of `method`; `additive`: srk's for additive noise."""
    if method == SDE_EULER or method == SDE_MILSTEIN:
        var t = SdeTable([STAGE_F, STAGE_G], [Float32(0), Float32(0)])
        t.reads(2, 0, _DW, Float32(1))
        t.reads(2, 1, _DW, Float32(1))
        return t^
    if method == SDE_EULER_HEUN:
        var t = SdeTable([STAGE_F, STAGE_G, STAGE_G], [Float32(0), Float32(0), Float32(1)])
        t.reads(2, 1, _DW, Float32(1))
        t.reads(3, 0, _DW, Float32(1))
        t.reads(3, 1, _DW, Float32(0.5))
        t.reads(3, 2, _DW, Float32(0.5))
        return t^
    if method == SDE_HEUN:
        var t = _pair_table(Float32(1))
        for s in range(2, 4):  # small-loop(the two later stages)
            t.reads(s, 0, _DW, Float32(1))
            t.reads(s, 1, _DW, Float32(1))
        for r in range(4):  # small-loop(the stages)
            t.reads(4, r, _DW, Float32(0.5))
        return t^
    if method == SDE_MIDPOINT:
        var t = _pair_table(Float32(0.5))
        for s in range(2, 4):  # small-loop(the two later stages)
            t.reads(s, 0, _DW, Float32(0.5))
            t.reads(s, 1, _DW, Float32(0.5))
        t.reads(4, 2, _DW, Float32(1))
        t.reads(4, 3, _DW, Float32(1))
        return t^
    if additive:  # SRA1: F1 at y; G1 at t + h, G2 at t; F2 at t + 3 h / 4 and y + 3 h F1 / 4 + 3 G1 U / (2 h)
        var t = SdeTable([STAGE_F, STAGE_G, STAGE_G, STAGE_F], [Float32(0), Float32(1), Float32(0), Float32(0.75)])
        t.reads(3, 0, _DW, Float32(0.75))
        t.reads(3, 1, _AREA, Float32(1.5))
        t.reads(4, 0, _DW, Float32(1.0 / 3.0))
        t.reads(4, 3, _DW, Float32(2.0 / 3.0))
        t.reads(4, 1, _DW, Float32(1))
        t.reads(4, 1, _AREA, Float32(-1))
        t.reads(4, 2, _AREA, Float32(1))
        return t^
    # SRI1W1: F1, G1 at y; F2 at t + 3 h / 4; G2 at t + h / 4, G3 at t + h, G4 at t + h / 4 (the paper's third and fourth drift
    # stages have the weight 0 and stand at y: its G4 reads the third, which is F1)
    var t = SdeTable([STAGE_F, STAGE_G, STAGE_F, STAGE_G, STAGE_G, STAGE_G],
                     [Float32(0), Float32(0), Float32(0.75), Float32(0.25), Float32(1), Float32(0.25)])
    t.reads(2, 0, _DW, Float32(0.75))
    t.reads(2, 1, _AREA, Float32(1.5))
    t.reads(3, 0, _DW, Float32(0.25))
    t.reads(3, 1, _ROOT, Float32(0.5))
    t.reads(4, 0, _DW, Float32(1))
    t.reads(4, 1, _ROOT, Float32(-1))
    t.reads(5, 0, _DW, Float32(0.25))
    t.reads(5, 1, _ROOT, Float32(-5))
    t.reads(5, 3, _ROOT, Float32(3))
    t.reads(5, 4, _ROOT, Float32(0.5))
    t.reads(6, 0, _DW, Float32(1.0 / 3.0))
    t.reads(6, 2, _DW, Float32(2.0 / 3.0))
    t.reads(6, 1, _DW, Float32(-1))
    t.reads(6, 3, _DW, Float32(4.0 / 3.0))
    t.reads(6, 4, _DW, Float32(2.0 / 3.0))
    t.reads(6, 1, _TWICE, Float32(-1))
    t.reads(6, 3, _TWICE, Float32(4.0 / 3.0))
    t.reads(6, 4, _TWICE, Float32(-1.0 / 3.0))
    t.reads(6, 1, _AREA, Float32(2))
    t.reads(6, 3, _AREA, Float32(-4.0 / 3.0))
    t.reads(6, 4, _AREA, Float32(-2.0 / 3.0))
    t.reads(6, 1, _THRICE, Float32(-2))
    t.reads(6, 3, _THRICE, Float32(5.0 / 3.0))
    t.reads(6, 4, _THRICE, Float32(-2.0 / 3.0))
    t.reads(6, 5, _THRICE, Float32(1))
    return t^
