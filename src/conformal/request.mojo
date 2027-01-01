# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""One conformal RUN as Int64 words (lane cov-nf-c-gpu-conformal, 2026-12-01, the GPU-gap round): what the family's
doors (bindings/conformal_array_door.mojo, bindings/conformal_estimator_door.mojo) hand to a column. The host column
reads it in conformal/run.mojo `run_host`, the device column in conformal/device.mojo `run_device` (the GPU binding
`_mojolearn_x_conformal`'s typed table, conformal/native_entry.mojo). Both read the same fields in the same order (`ConfReq.read`), so a
request means one thing on every column.

Every buffer is an address of host memory the door owns and keeps alive for the call: inputs are float64 words
(`in0` .. `in5`, `levels`), outputs are float64 words unless the op says otherwise (`out0` .. `out4`; 0 = not wanted).
Float parameters travel as their IEEE words (`w0`, `w1`), the seed as its 64 bits. No Python object, no module state.

THE OPS (field use; `nl` the level count, `levels` their words):
  CR_SPLIT          in0 y, in1 yhat_c, in2 sigma_c, m, flag normalized, clip; in3 yhat, in4 sigma, n (0: no test
                    rows); out0 intervals (n, 2, nl), out1 scores (m), out2 sorted scores (m)
  CR_SORTED_IV      in0 sorted scores, m, clip, flag normalized, in3 yhat, in4 sigma, n; out0 intervals
  CR_CLASS          in0 proba_c (m, k), in1 codes, m, k, kind, last, kreg (-1 estimate), w0 lambda, seed; in3 proba
                    (n, k), n; out0 sets (uint8, (n, k, nl)), out1 q (nl), out2 k_reg words (nl), out3 scores
                    (passes * m; passes = nl when RAPS estimates k_reg, else 1)
  CR_CLASS_SETS     in3 proba (n, k), n, k, kind, last, w0 lambda, seed, in0 q (nl), in1 k_reg words (nl); out0 sets
  CR_REG_COVERAGE   in0 y (n), in1 intervals (n, 2, nl), n; out0 (nl)
  CR_REG_WIDTH      in1 intervals, n; out0 (nl)
  CR_CLASS_COVERAGE in0 codes (n), in2 sets (uint8 (n, k, nl)), n, k; out0 (nl)
  CR_CLASS_WIDTH    in2 sets, n, k; out0 (nl)
  CR_FOLDS          n, k splits, seed; out0 folds (int32, n)
  CR_CROSS          in0 y, in1 oof, in2 folds (words), n, in3 mu (k, m), k folds, m test rows, in4 yhat (base),
                    kind method, clip; out0 intervals (m, 2, nl)
  CR_CROSS_IV       in0 resid, in5 sorted resid, in2 folds, n, in3 mu, k, m, in4 yhat, kind method, clip; out0
  CR_AGGREGATE      in3 mu (k, m), k, m, kind how (0 mean, 1 median); out0 (m)
  CR_CQR            in0 y, in1 lo_c, in2 hi_c, m, in3 lo, in4 hi, n, w0 c, flag symmetric, clip; out0 intervals
                    (n, 2) (0 when n = 0), out1 scores (m, 2), out2 sorted low, out3 sorted high, out4 sorted sym
  CR_CQR_IV         in0 sorted low, in1 sorted high, in2 sorted sym, m, in3 lo, in4 hi, n, w0 c, flag, clip; out0
  CR_ACI            in0 y, in1 yhat, n, w0 c, w1 gamma, kreg window; out0 intervals (n, 2), out1 alpha (n)
  CR_CHECK          (the device column alone; lane w911) in0 the n words lent there, kind CHECK_*, k classes; out0 two host
                    words: the first row the check refuses (Int64, -1 none) and its word
  CR_CODES          (the device column alone) in0 the n labels lent there, in1 the k ascending classes; out0 (n), device
                    memory: each label's class index, or -1 (CR_CHECK's CHECK_CODES then finds the first)
  CR_PLACE          (the device column alone) in0 n words, in1 their n places (int64; 0: kreg, kreg + 1, ...); out0, the m
                    words at a device address, holds them there
  CR_LOG            in0 the n words, flag; out0 (n): flag 0 the logs of residuals, flag 1 the scales of such logs (words.mojo
                    `cw_log_residual`, `cw_scale_of`)

LENT ON THE DEVICE (lane w911, 2026-12-25; docs/plans/SCIENTIFIC_COMPOSITION.md part (d) T2): `lent` says which of the
request's arrays lie in device memory (LENT_IN0 << k for in<k>, LENT_OUT0, LENT_OUT1): the device column reads such an
input where it lies and leaves such an output there. 0 for a request over host buffers.
"""
from std.memory import bitcast

comptime CR_SPLIT = 1
comptime CR_SORTED_IV = 2
comptime CR_CLASS = 3
comptime CR_CLASS_SETS = 4
comptime CR_REG_COVERAGE = 5
comptime CR_REG_WIDTH = 6
comptime CR_CLASS_COVERAGE = 7
comptime CR_CLASS_WIDTH = 8
comptime CR_FOLDS = 9
comptime CR_CROSS = 10
comptime CR_CROSS_IV = 11
comptime CR_AGGREGATE = 12
comptime CR_CQR = 13
comptime CR_CQR_IV = 14
comptime CR_ACI = 15
comptime CR_CHECK = 16
comptime CR_CODES = 17
comptime CR_PLACE = 18
comptime CR_LOG = 19

#: CR_CHECK's tests of a word: finite; not NaN; a class index in [0, k); above zero.
comptime CHECK_FINITE = 0
comptime CHECK_NOT_NAN = 1
comptime CHECK_CODES = 2
comptime CHECK_POSITIVE = 3

#: `lent`'s bits (module note)
comptime LENT_IN0 = 1
comptime LENT_OUT0 = 256
comptime LENT_OUT1 = 512

#: The word count of every request (the fields below, in order, after the op word).
comptime CR_WORDS = 25


struct ConfReq(Movable):
    """The fields of one request (see the module docstring for each op's use)."""
    var op: Int
    var in0: Int
    var in1: Int
    var in2: Int
    var in3: Int
    var in4: Int
    var in5: Int
    var levels: Int
    var out0: Int
    var out1: Int
    var out2: Int
    var out3: Int
    var out4: Int
    var m: Int
    var n: Int
    var nl: Int
    var k: Int
    var kind: Int
    var last: Int
    var kreg: Int
    var flag: Int
    var clip: Int
    var w0: UInt64
    var w1: UInt64
    var seed: UInt64
    var lent: Int

    def __init__(out self, op: Int):
        self.op = op
        self.in0 = 0
        self.in1 = 0
        self.in2 = 0
        self.in3 = 0
        self.in4 = 0
        self.in5 = 0
        self.levels = 0
        self.out0 = 0
        self.out1 = 0
        self.out2 = 0
        self.out3 = 0
        self.out4 = 0
        self.m = 0
        self.n = 0
        self.nl = 0
        self.k = 0
        self.kind = 0
        self.last = 0
        self.kreg = 0
        self.flag = 0
        self.clip = 0
        self.w0 = UInt64(0)
        self.w1 = UInt64(0)
        self.seed = UInt64(0)
        self.lent = 0

    def words(self) -> List[Int64]:
        """The request as CR_WORDS + 1 words (op first)."""
        var w = List[Int64](length=CR_WORDS + 1, fill=Int64(0))
        w[0] = Int64(self.op)
        w[1] = Int64(self.in0)
        w[2] = Int64(self.in1)
        w[3] = Int64(self.in2)
        w[4] = Int64(self.in3)
        w[5] = Int64(self.in4)
        w[6] = Int64(self.in5)
        w[7] = Int64(self.levels)
        w[8] = Int64(self.out0)
        w[9] = Int64(self.out1)
        w[10] = Int64(self.out2)
        w[11] = Int64(self.out3)
        w[12] = Int64(self.out4)
        w[13] = Int64(self.m)
        w[14] = Int64(self.n)
        w[15] = Int64(self.nl)
        w[16] = Int64(self.k)
        w[17] = Int64(self.kind)
        w[18] = Int64(self.last)
        w[19] = Int64(self.kreg)
        w[20] = Int64(self.flag)
        w[21] = Int64(self.clip)
        w[22] = bitcast[DType.int64](self.w0)
        w[23] = bitcast[DType.int64](self.w1)
        w[24] = bitcast[DType.int64](self.seed)
        w[25] = Int64(self.lent)
        return w^

    @staticmethod
    def read(address: Int, count: Int) raises -> ConfReq:
        """The request of `count` words at `address` (a door-owned buffer, alive for the call)."""
        if count != CR_WORDS + 1:
            raise Error("RuntimeError: a conformal request holds " + String(CR_WORDS + 1) + " words, got "
                        + String(count))
        var p = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=address)
        var q = ConfReq(Int(p[unsafe_offset=0]))
        q.in0 = Int(p[unsafe_offset=1])
        q.in1 = Int(p[unsafe_offset=2])
        q.in2 = Int(p[unsafe_offset=3])
        q.in3 = Int(p[unsafe_offset=4])
        q.in4 = Int(p[unsafe_offset=5])
        q.in5 = Int(p[unsafe_offset=6])
        q.levels = Int(p[unsafe_offset=7])
        q.out0 = Int(p[unsafe_offset=8])
        q.out1 = Int(p[unsafe_offset=9])
        q.out2 = Int(p[unsafe_offset=10])
        q.out3 = Int(p[unsafe_offset=11])
        q.out4 = Int(p[unsafe_offset=12])
        q.m = Int(p[unsafe_offset=13])
        q.n = Int(p[unsafe_offset=14])
        q.nl = Int(p[unsafe_offset=15])
        q.k = Int(p[unsafe_offset=16])
        q.kind = Int(p[unsafe_offset=17])
        q.last = Int(p[unsafe_offset=18])
        q.kreg = Int(p[unsafe_offset=19])
        q.flag = Int(p[unsafe_offset=20])
        q.clip = Int(p[unsafe_offset=21])
        q.w0 = bitcast[DType.uint64](p[unsafe_offset=22])
        q.w1 = bitcast[DType.uint64](p[unsafe_offset=23])
        q.seed = bitcast[DType.uint64](p[unsafe_offset=24])
        q.lent = Int(p[unsafe_offset=25])
        return q^
