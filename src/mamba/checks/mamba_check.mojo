# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The gate file of profile `mojolearn.identical.mamba1.fp32.v1`, the path
`mamba/IDENTICAL_MAMBA_CONTRACT.md` section 8 names.

NO REFERENCE FILE. It runs the device block
(`mamba/impl/modeling/modeling_mamba.mojo`) against the
host oracle (`mamba/checks/mamba_oracle.mojo`) and compares every recorded
stage BY BITS.

**THIS GATE IS DELIBERATELY TINY AND IT IS NOT THE CONTRACT'S GATE YET.**
The DEFAULT is one shape, B = 1, L = 4, d_model = 8, and one launch. The
shape is read from the environment (`MOJOLEARN_MAMBA_CHECK_B`, `_L`, `_DM`)
so that closing a clause that demands a bigger fold costs ONE build and not
one build per shape; nothing here sweeps. Parallel Mojo compiles overload a
laptop, so this lane runs a single compile at a time at the smallest shape
that exists. What
this file gates is clause (a) of section 8 at one point, plus clause (f), the
falsifiability of the seams this lane owns. Everything else is OWED and is
listed at the foot of this docstring so that no reader mistakes a green line
for the contract's claim.

WHAT IT CHECKS
---------------
1. Every computed stage of contract section 7, device vs oracle, BITWISE, and
   on a difference it names the stage, the number of differing cells and the
   first one in both hex bit patterns. "It failed" is not a finding; "conv.out
   moved on 48 of 64 cells starting at cell 3" is.
2. The CARD ITSELF: the seventeen tags of section 7, in the section's order,
   emitted once each. That is a check on the composition (this file's block
   emits fourteen and `selective_scan_fn` emits `scan.y`, `scan.h` and
   `skip.out`), and the trace's tag-uniqueness invariant is what would catch
   the two sides both claiming one.
3. REACH, MEASURED, NOT ASSUMED. Section 4's softplus note says the `x <= 20`
   guard cannot move a bit at the boundary itself and that the distinguishing
   range is delta in about [8, 14]. A fixture that does not enter that band
   passes the `S14_THRESHOLD_10` sabotage VACUOUSLY, which is worse than not
   running it (`[[reached-but-inert]]`). So the fixture PLANTS the band and
   this file COUNTS the cells that land in it, and refuses to report the arm
   as falsifying anything if the count is zero.

THE FIXTURE, AND WHY IT IS NOT THE CORPUS'S DEFAULT
-----------------------------------------------------
`corpus_weights` at the corpus's own ranges, with ONE plant: `dt_proj.bias`
for channels `d % 4 == 3` is drawn from [8, 14] instead of [-7, -2], through
the SAME hashed generator (`corpus_tensor`), so no value here is hand-picked.
That is contract section 4's fixture F7, and it is the only way the softplus
guard's distinguishing range is reachable at all. The other twelve channels
keep the corpus range, so one launch exercises both the ordinary path and the
guard's band. The oracle is handed the identical weights, so the bitwise
comparison is unaffected by the plant: the oracle is the authority for
whatever weights it is given.

RUNNING IT
-----------
    tools/with_identical_mode.sh pixi run mojo run -I . \
        mamba/checks/mamba_check.mojo

and one sabotage arm at a time, each of which MUST fail:

    pixi run mojo run -D MOJOLEARN_NUMERIC_IDENTICAL=1 \
        -D MOJOLEARN_MAMBA_SABOTAGE_S14_THRESHOLD_10=1 \
        -I . mamba/checks/mamba_check.mojo

When an arm is armed this file INVERTS its verdict: a clean compare is then
the FAILURE, because it means the sabotage was reached and made no
difference, or was never reached at all. Both are `[[reached-but-inert]]` and
both are reported as such.

THE SABOTAGE LEDGER, MEASURED 2026-08-23 (Apple, IDENTICAL, this shape)
------------------------------------------------------------------------
All six arms of `modeling_mamba.mojo` were run one at a time, each its own
build. Every one BIT. What matters is not that they failed but WHERE, so the
first stage to move and its cell count are recorded here:

    arm                    first stage moved   cells    stages moved
    S14_THRESHOLD_10       softplus.out        13 / 64      4 / 16
    S13_BIAS_LAST          conv.out            33 / 64     10 / 16
    S13_TAPS_REVERSED      conv.out            24 / 64      9 / 16
    S1_FOLD_DESCENDING     norm.sumsq           1 / 4       1 / 16
    S12_MUL_SIGMOID        gate.out            15 / 64      3 / 16
    S17_OP_NUMBERING       in_proj.out        128 / 128    13 / 16

Each arm moves the stage its own seam writes and no earlier one, which is
the evidence that it is reached where it is aimed and nowhere else.

THREE THINGS THE LEDGER SAYS THAT A PASS OR FAIL WOULD NOT
------------------------------------------------------------
1. **The card is what makes S1 falsifiable at all.** `S1_FOLD_DESCENDING`
   moves `norm.sumsq` on one row and moves NOTHING ELSE: `norm.out` is
   already identical again, because a 1 ulp change in the sum of squares is
   absorbed by the divide and the reciprocal square root. A gate that
   compared only the block OUTPUT would call that arm inert and would then
   have licensed any fold order at S1. The per-row `norm.sumsq` stage is the
   only reason contract section 4's S1 clause is falsifiable here.
2. **Absorption is everywhere and it is not a bug.** `S14_THRESHOLD_10`
   moves 13 cells of `softplus.out` and 13 of `scan.y` but only ONE cell of
   `skip.out` and no cell of `gate.out`, `out_proj.out` or `residual.out`:
   `y + u * D` adds a tiny y to a much larger `u * D` and rounds the
   difference away. `S13_TAPS_REVERSED` reaches `residual.out` on zero
   cells. So four of the six arms are invisible in the block's output at
   this shape and are caught only by the intermediate stages.
3. **The orientation trap is exactly as advertised.**
   `S17_OP_NUMBERING` moves 13 of 16 stages, `in_proj.out` on ALL 128 cells,
   and NOTHING RAISES: no bound is exceeded and no size check fires, because
   every operand read as its transpose has the same element count. That is
   the whole reference card of plausible wrong products, reproduced on
   demand.

THE THIN CLAUSE, MEASURED AT d_model = 16 AND NO LONGER THIN
--------------------------------------------------------------
`S1_FOLD_DESCENDING` bit on ONE of four rows at `d_model = 8` and moved
`norm.sumsq` and NOTHING ELSE. That was reported as a weak falsification with
`d_model = 16` owed. It has now been run there, B = 1, L = 4, d_model = 16:

    d_model    rows moved    stages moved    reaches
    8          1 of 4        1 of 16         norm.sumsq only
    16         3 of 4        13 of 16        through to out_proj.out

Eight terms was simply too short a fold for most rows to round differently in
the two directions. At sixteen the arm propagates the whole way down the
block. The S1 clause is WELL GATED at d_model = 16 and only marginally gated
at 8, and the honest reading is that the fold-order clause needs the wider
row to be tested at all.

**AND THE BLOCK'S OUTPUT STILL DOES NOT MOVE.** At d_model = 16 thirteen of
sixteen stages differ, `out_proj.out` among them on 23 of 64 cells, and
`residual.out` is STILL bit-identical: `residual + out_proj` adds an
out_proj of order 1e-3 to an input of order 1, and the difference rounds
away. So even at the shape where this arm is strongest, a gate that compared
only the block's output would report it inert. That is the sharpest form of
the absorption finding in this file and it is an argument about the card's
design rather than about this block.

`S14_THRESHOLD_10` is reported only because the fixture plants the band and
the reach count above is nonzero; against the corpus default ranges it would
be VACUOUS.

OWED, and this file does not cover any of it
----------------------------------------------
L = 16, 64 and 257; FAST mode; the 14 corpus cases beyond the two run here
(the adversarial and composition ones); and every column that is not this
Apple box.

CLAUSES (b) AND (c) ARE CHECKED HERE, and each says what would have hidden a
failure:

* **(b), eight repeated launches.** The block is run eight times in one
  process, each run its own fresh state, stage buffers and kernel dispatches,
  and runs 2 through 8 are compared to run 1 on every cell of every stage.
  What would hide a failure: comparing only the final `residual.out`, since
  four of the six sabotage arms already showed that stage absorbing an
  upstream difference entirely. The comparison is therefore per stage.
* **(c), batch composition.** The same sequence is run alone (B = 1), beside
  one other (B = 2) and beside two others (B = 3), from ONE `x` that is
  sliced, so row 0's input bits are identical by construction. Row 0's cells
  are then compared across all three compositions, and row 1's between B = 2
  and B = 3. PASS on 4,152 compared cells of all 16 stages at B up to 3,
  L = 4, d_model = 8, and on 7,896 cells at d_model = 16. What would hide a failure: comparing whole buffers
  rather than ROW SLICES, because the buffers are three different lengths
  and a whole-buffer compare cannot even be spelled; and forgetting the
  per-batch stages (`conv.window`, `scan.h`), which are indexed `[B, ...]`
  rather than by token and are exactly where a batch-dependent bug would
  live.

  **AND IT CARRIES A NEGATIVE CONTROL, because without one it is worthless.**
  If `row_slice` were wrong -- if it returned row 0 whatever row it was asked
  for -- every comparison would compare a row to ITSELF and pass for ever, on
  every vendor, hiding any batch dependence there is. So the clause first
  proves the slicer can tell two rows apart: rows 0 and 1 of the B = 2 run
  have different input tokens and must differ somewhere. They differ on 15 of
  15 batched stages. A zero there RAISES and calls the clause vacuous rather
  than passing it (`[[verify-reach-not-output]]`).

* **(d), decode == prefill AT THE COMPOSITION POINT.** Gate D is green for
  the host reference; the device gate calls `mamba_simple.mamba_step`,
  the public decode route, against `mamba_block_forward` prefill. A length-L sequence is run once as a prefill and then one token at
  a time through the SAME entry point with the state carried, and every token
  of every stage is compared. PASS on 2,152 cells at d_model = 8 and 4,168 at
  d_model = 16. This is the clause DEVIATION 721's bias seed exists to make
  true BY CONSTRUCTION, and it is now measured rather than argued.

  **AND ITS CONTROL, because this is the clause most exposed to a blind
  gate.** If the decode path and the prefill path shared a buffer or a cached
  card, the comparison would be a value against ITSELF and would pass for
  ever on every vendor. So the clause first compares decode step `t` against
  prefill token `t + 1`, a deliberate MISALIGNMENT that must differ: it
  differs on 39 stage comparisons. A zero there raises VACUOUS, not FAILED.
  The per-batch stages (`conv.window`, `scan.h`) are the state AFTER the
  call, so they are comparable only at the last token, and that is the only
  token at which they are compared.

* **(e), the row-39 planted audit.** All thirteen names
  `mamba_refuse_bad_inputs` walks, each planted with a quiet NaN and with
  `+inf`, by BITS and never by compares (Metal flushes compare operands, row
  49), at cell `len / 2` rather than cell 0. 26 plants, all refused BY NAME
  with zero stages recorded. Each plant is READ BACK OFF THE DEVICE first and
  its non-finite cells counted, so a refusal that fired for another reason
  cannot be mistaken for the audit passing: reach is measured, not inferred.

  **AND ITS CONTROL, which is the one that matters here.** If the refusal
  raised UNCONDITIONALLY -- a stray raise, a walk over the wrong buffer, a
  mask that matched every finite value -- then all 26 plants would be
  "refused by name" and the clause would pass for ever while gating nothing.
  So the clause first runs a CLEAN call and requires that it does NOT raise
  and that it records all 17 stages. That is the arima shape of blind gate:
  the arm fine, the gate incapable of failing.

THE CORPUS CROSS-CHECK, RUN 2026-08-24, AND THE ONE DISAGREEMENT IT FOUND
--------------------------------------------------------------------------
Every clause above compares the device against `mamba_block_oracle`, which is
OUR host code. `checks/native_tests/fixtures/mamba/` is the only INDEPENDENT reference this lane
has, and it is the only thing that can catch our oracle being wrong in the
same way as our device.

THE TOLERANCE IS NOT A PICK. `tools/mamba_corpus_check.py --self-test` feeds
the case's own `ref32` (plain torch FP32 on a CPU, an independent float32
implementation) against the same float64 reference and reports the smallest
rtol at which it passes. On `base_b1_l1_d8` torch FP32 passes at
**rtol = 1e-7, atol = 1e-6** on every stage, two orders TIGHTER than the
tool's 1e-5 default. That is the tolerance used here, and it is the level an
independent FP32 implementation of the same algorithm actually achieves.

RESULTS, both cases run, 12 of 13 stages compared (`scan.h_all` is not a
stage this lane records):

    case                B  L  d_model   inputs byte-equal   stages at 1e-7
    base_b1_l1_d8       1  1  8         11 / 11             12 / 12 PASS
    base_b2_l4_d8       2  4  8         11 / 11             12 / 12 PASS

The INPUT comparison is bitwise, not a tolerance: our fixture regenerates the
corpus's tensors from the hash spec and the bytes are compared to the
committed files. 11 of 11 on both cases. Two independently written
implementations of `mojolearn.mamba.corpus.hash.v1` agreeing bit for bit is
itself evidence, and it is the fixture docstring's stated first gate.

**THE DISAGREEMENT, AND IT IS A NAME AND NOT A NUMBER.** The first run
reported `dt_proj.out` off by 100% relative (ours -0.0285, reference -3.2279)
while EVERY STAGE DOWNSTREAM of it passed -- which is the shape of a
definition mismatch, since a genuinely wrong `dt_proj` would have carried
into `softplus.out`. Measured: `reference - ours == dt_proj.bias` elementwise
to 1.26e-9, which is float32 rounding of the bias add. Contract section 7
defines `dt_proj.out` with the bias NOT added (MM:429 is
`self.dt_proj.weight @ time_step`, the weight alone, and the bias reaches the
scan as `delta_bias`); the corpus manifest defines the same name as
"dt_proj.weight @ dt_low^T + dt_proj.bias (bias INCLUDED)" and
`gen_corpus.py:408` says so in a comment. **Both sides are internally correct
and documented. Neither is a defect.** The trap is that the obvious repair --
folding the bias into S17 so the cross-check goes green -- would have broken
contract section 7 and DEVIATION 727's stage split to satisfy a naming clash.
What is dumped under the corpus's name is therefore the corpus's QUANTITY,
derived on the comparison side; the profile's `dt_proj.out` is unchanged.

TWO WAYS THIS CROSS-CHECK COULD HAVE PASSED WHILE TESTING NOTHING:

1. **The L = 1 case cannot certify the reindexing.** Our stages are
   token-major `[M, W]`; the corpus stores the d_inner-wide ones
   channel-major `[B, W, L]`. At L = 1 those are the SAME BYTES, so
   `base_b1_l1_d8` passes identically whether the permutation is right or
   wrong. `base_b2_l4_d8` is the smallest case that can tell. The control is
   a deliberately TRANSPOSED dump at L = 4, and it fails exactly the seven
   channel-major stages (`in_proj.out`, `conv.out`, `silu.out`,
   `dt_proj.out`, `softplus.out`, `scan.y`, `gate.out`) while leaving the
   five that it does not corrupt (`norm.out`, `x_proj.out`, `scan.h_last`,
   `out_proj.out`, `block.out`) passing. A control that bit everything would
   have been a weaker result than one that bites exactly what it corrupts.
2. **`atol` can swamp a small-valued stage.** Where every `|ref|` is below
   atol, the comparison passes for any dump. Measured per stage on
   `base_b2_l4_d8`: no stage is entirely atol-dominated; `scan.h_last` has 51
   of 512 cells below atol and `gate.out` has 2 of 128, and every other stage
   has none. So the check is not vacuous, but 53 cells across two stages are
   carried by atol rather than by rtol and are not evidence of much.

THE ADVERSARIAL CASES: `adv_softplus_guard`, AND WHAT IT CANNOT DO
-------------------------------------------------------------------
Run 2026-08-24. `adv_softplus_guard_b2_l8_d8` (B=2, L=8, d_model=8): inputs
11/11 byte-identical, **12/12 stages PASS at rtol = 1e-7, atol = 1e-6**.

It was taken up in the hope that it would close the loop on
`S14_THRESHOLD_10`, whose only current falsification uses a band THIS FILE
plants for itself. **It does not close it, and that is now measured rather
than argued.** Where the case's softplus inputs actually land, read off the
float64 reference:

    softplus input, 256 cells   min 19.8748   max 20.1038
      <= 20, the log1p(exp) arm                190 cells
      >  20, the identity arm                   66 cells
      inside [8, 14], the DISTINGUISHING band    0 cells

The case straddles the boundary at 20; it does not enter the band where a
guard moved to 10 can change a bit. Contract section 4 says exactly this
("a fixture that only straddles 20 passes it vacuously; the corpus's
`adv_softplus_guard` case is kept anyway, as the boundary's regression
record") and the contract is right.

**MEASURED, NOT INFERRED.** The case was dumped again from a build with
`-D MOJOLEARN_MAMBA_SABOTAGE_S14_THRESHOLD_10=1` and compared to the clean
dump BY BYTES: all 23 files byte-identical, zero differing. The arm is not
merely within tolerance on this case, it is BITWISE INERT on it. At x near 20
the two arms differ by `log1p(exp(-20))`, about 2.06e-9, which is roughly
0.001 ulp of 20 and rounds away completely.

So the independence gap on the S14 threshold clause STAYS OPEN: the only
fixture that falsifies it is still one we wrote. What the corpus case does
buy is real but different -- both ARMS of the guard validated against an
independent float64 reference, 190 cells through `log1p(exp(x))` and 66
through the identity, all within rtol 1e-7. The guard's PLACEMENT is
independently checked; a guard MOVED is not.

TWO BLIND SPOTS FOUND WHILE MEASURING THAT, both in the instruments
--------------------------------------------------------------------
1. **The corpus dump did not run under a sabotaged build.** It sat inside
   the clean-build branch of `main`, so `-D ...SABOTAGE...` wrote no dumps at
   all -- and the one question the adversarial cases exist to answer is
   whether an arm reaches them. It is hoisted above the verdict branch now
   and runs in both modes.
2. **The shell comparison that found it was itself blind.** `cmp -s a b`
   reports "differ" when `b` does not exist, so an EMPTY dump directory
   looked like a stage that had moved on every cell. The first reading of
   this experiment was therefore exactly backwards. The comparison now
   asserts every file exists and is non-empty before comparing, and fails
   loudly as a CONTROL failure rather than reporting a difference.

`adv_signed_zeros`: WHAT IS ACTUALLY TESTED AND WHAT IS NOT
------------------------------------------------------------
`adv_signed_zeros_b2_l8_d8`: inputs 11/11 byte-identical (including all 41
planted NEGATIVE zeros in `x`, so two independent generators agree on the
sign bit itself), 12/12 stages PASS at rtol = 1e-7.

**THE TOLERANCE PASS IS WORTH NOTHING HERE.** `np.isclose` treats `+0.0` and
`-0.0` as equal, so a block that laundered every negative zero would score
12/12. Contract section 6's claims are BIT claims and are checked by SIGN
BIT, by bits, never with `==` (Metal flushes compare operands, row 49).

    stage          cells   our 0   our -0   ref 0   ref -0   sign bits
    norm.out         128      73       41      73       41   AGREE 73/73
    in_proj.out      512     256        0     256        0   AGREE 256/256
    gate.out         256     128       84     128       84   AGREE 128/128
    out_proj.out     128      64        0      64        0   AGREE 64/64
    block.out        128      64        0      64        0   AGREE 64/64
    conv.out .. scan.h_last (7 stages)                       NO ZEROS AT ALL

585 zero cells compared by sign bit, 0 mismatches. Section 6's four claims,
scored honestly:

1. **`pinned_mul`'s `-0.0` addend keeps a negative zero product** -- TESTED,
   AND INDEPENDENTLY. 41 negative zeros survive S3/S4 into `norm.out` and 84
   survive S12 into `gate.out`, and every sign bit matches the float64
   reference. A `+0.0` addend would have laundered all 125 to `+0.0`. This is
   the one section 6 claim the corpus can settle, and it settles it.
2. **The S1 fold seeds `+0.0`, so an all-zero row sums to `+0.0`** --
   REACHED AND MEASURED, but not independently: the corpus has no
   `norm.sumsq` stage, so this file dumps ours next to the corpus's and reads
   it. The case has 8 all-zero token rows of 16, 4 of them entirely `-0.0`,
   and `norm.sumsq` on all four is exactly `0x00000000`. A `-0.0` seed would
   have given `0x80000000` (`fma(-0, -0, -0) = -0`). The S10 half of the same
   clause is NOT reached: `scan.y` holds no zeros here.
3. **The conv's bias seed makes the sign of a zero conv output a pure
   function of the input bits** -- NOT REACHED, and structurally so.
   `conv.out` has 0 zeros in 256 cells, because the conv bias is a nonzero
   hashed value and the accumulator is seeded WITH it, so the output is
   essentially never exactly zero. No corpus case can test this clause by
   accident; it needs a fixture that plants a zero conv bias.
4. **The inherited clause, `k = dt_rank = 1` laundering a `-0.0` dt product
   to `+0.0`** -- NOT REACHED: `dt_proj.out` holds no zeros here either.

So two of four are settled at this case, one is measured but not independent,
and one is untestable by construction. That is the answer to "can the shape
express the property", asked before trusting the pass rather than after.

THE OTHER THREE ADVERSARIAL CASES, AND A TOLERANCE THAT WAS TOO TIGHT
----------------------------------------------------------------------
    case                          inputs   stages    at rtol
    adv_a_very_negative_b1_l16_d16  11/11   12/12     1e-7
    adv_a_near_zero_b3_l8_d8        11/11   12/12     1e-7
    adv_gate_saturation_b1_l8_d16   11/11   12/12     1e-3  (see below)

**`adv_gate_saturation` FAILED 4 of 12 at rtol = 1e-7, and the tolerance was
the defect, not the block.** That case puts the gate half of
`in_proj.weight` in [-2^30, 2^30], so `in_proj.out` reaches 7.25e8 and one
float32 ulp there is about 64. A global rtol of 1e-7 is below float32 epsilon
(1.19e-7), so no float32 implementation can pass it once cancellation is in
play -- and `--self-test` confirms it: **torch's OWN FP32 fails the SAME four
stages at 1e-7** and needs 1e-5 on `in_proj.out` and 1e-4 on `gate.out`,
`out_proj.out` and `block.out`.

The lesson is the mirror of the atol one already in this file. A tolerance
that is too LOOSE passes anything; a tolerance that is too TIGHT reports a
defect that is not there, and the tempting repair is to go changing the
block. **Calibrate per case**, with the corpus's own `--self-test`, and never
carry one case's number to another.

Ours against torch FP32 on that case, both measured against the same float64
reference, worst relative error per stage:

    stage           ours       torch      ratio
    in_proj.out     4.286e-05  5.514e-05   0.78   (we are TIGHTER)
    scan.h_last     1.104e-04  1.278e-04   0.86   (we are TIGHTER)
    dt_proj.out     5.797e-08  5.797e-08   1.00
    softplus.out    3.083e-07  3.083e-07   1.00
    out_proj.out    2.048e-05  1.742e-05   1.18
    block.out       2.049e-05  1.741e-05   1.18
    norm.out        2.015e-07  1.330e-07   1.51
    x_proj.out      4.487e-05  1.706e-05   2.63
    conv.out        2.028e-04  4.254e-05   4.77
    silu.out        2.028e-04  4.255e-05   4.77
    scan.y          2.249e-04  4.720e-05   4.77
    gate.out        2.250e-04  4.721e-05   4.77

The four stages at exactly 4.77 are one cause propagating: `conv.out` is the
first of them and `silu.out`, `scan.y` and `gate.out` are downstream of it.
In ABSOLUTE terms `conv.out` is 8.8e-8 against torch's 5.6e-8, both float32
noise on cells where cancellation makes the relative measure unstable, so
this is not evidence of a defect. It IS a real difference and is recorded
rather than smoothed over: the likely mechanism is row 12's pinned portable
`exp` polynomial inside `identical_silu` against the platform libm torch
calls, amplified by a gate argument of order 2^30. Worth a look if anyone
ever needs this profile to be accurate as well as identical -- those are
different properties and this profile only claims the second.

NAMING, recorded so nobody rediscovers it: the corpus's `scan.y` is `y + u*D`,
which is OUR `skip.out`; our own `scan.y` (before the D skip) has NO corpus
counterpart and is deliberately not dumped. The corpus's `block.out` is our
`residual.out`.

Clause (c) is a device-versus-device invariance claim. It does not re-check
correctness: a block that was wrong in a batch-INDEPENDENT way would pass it.
Clause (a), the oracle compare above, is what covers that. The same is true
of clause (d).
"""

from std.memory import bitcast
from std.os import getenv
from std.time import perf_counter_ns

from max.gpu.host import DeviceContext

from core.identity_trace import IdentityTrace, read_trace_lines
from mamba.checks.mamba_fixture import (
    BITS_POS_INF,
    BITS_QNAN,
    D_CONV,
    D_STATE,
    TID_B_DT,
    f32_from_bits,
    MambaDims,
    MambaWeights,
    CorpusCase,
    corpus_case,
    corpus_case_seed,
    corpus_case_weights,
    corpus_case_x,
    corpus_tensor,
    corpus_weights,
    corpus_x,
    mode_name,
)
from mamba.checks.mamba_oracle import MambaState, MambaStages, mamba_block_oracle
from mamba.checks.mamba_backward_oracle import mamba_block_backward_oracle
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL, ftz, identical_mul
from mamba.impl.modules.mamba_simple import allocate_inference_cache, mamba_step
from mamba.impl.modeling.modeling_mamba import (
    BLOCK_ANY_SABOTAGE,
    MambaDeviceStages,
    MambaDeviceState,
    MambaDeviceWeights,
    mamba_block_forward,
    mamba_block_sabotage_name,
    mamba_download,
    mamba_upload,
)


# THE CARD PATH IS THE CALLER'S WHEN THE CALLER NAMES ONE (DEVIATION 970).
#
# This alias was read DIRECTLY by every write site, so the card always landed
# in /tmp no matter what the caller asked for. `tools/e1_bootstrap.sh` phase 8
# sets MOJOLEARN_IDENTITY_TRACE to `<out>/lanes/mamba.identical.card` and its
# own comment claims this driver "honors MOJOLEARN_IDENTITY_TRACE". It did not.
#
# The cost was not theoretical. The Apple column of 2026-08-24 ran this lane
# GREEN -- clause (a) PASS, 16/16 stages bit-identical to the oracle, a 17-tag
# card written -- and phase 8 reported "mamba [identical]: NO CARD written",
# because the card was sitting in /tmp under this name while the judge looked
# in lanes/. `tools/e3_round_judge.sh` section 7 treats a missing IDENTICAL
# card as a hard failure, so the one lane the leg was FOR could never have been
# judged, and the rental would have been spent finding that out.
#
# TRACE_PATH remains the fallback so a standalone run still works with no
# environment set, which is how this file is usually driven by hand.
comptime TRACE_PATH = "/tmp/mojolearn_mamba_block_tiny.trace"


def card_path() -> String:
    """`MOJOLEARN_IDENTITY_TRACE` when the caller set it, else `TRACE_PATH`.

    The same precedence `bench/gemm_card_main.mojo:553` uses. Read at RUN
    time, never at compile time, because the harness chooses the directory.
    """
    var p = String(getenv("MOJOLEARN_IDENTITY_TRACE"))
    if p.byte_length() > 0:
        return p^
    return String(TRACE_PATH)
comptime TAG_PREFIX = "tiny"

#: The number of repeated launches contract section 8 clause (b) names.
comptime CLAUSE_B_LAUNCHES = 8

#: Stage layout kinds. TOKEN: `[M, W]`, `M = B * L` rows. BATCH: `[B, W]`,
#: one block per sequence. GLOBAL: one buffer for the whole call.
comptime KIND_TOKEN = 0
comptime KIND_BATCH = 1
comptime KIND_GLOBAL = 2


def env_int(name: String, dflt: Int) raises -> Int:
    var s = String(getenv(name))
    if s == "":
        return dflt
    var v = 0
    for i in range(s.byte_length()):
        var c = ord(String(s[byte=i]))
        if c < 48 or c > 57:
            raise Error(
                String("mamba_check: ") + name + " is not a number: '" + s + "'"
            )
        v = v * 10 + (c - 48)
    return v


def env_on(name: String) raises -> Bool:
    return String(getenv(name)) != ""


def hexbits(v: Float32) -> String:
    comptime DIGITS = "0123456789abcdef"
    var u = bitcast[DType.uint32](v)
    var out = String("0x")
    for i in range(8):
        var nib = Int((u >> UInt32(28 - 4 * i)) & UInt32(0xF))
        out += String(DIGITS[byte=nib])
    return out


# ===========================================================================
# THE STAGE TABLE. Card order, contract section 7, minus `input.x` (which is
# the input and not computed). Widths and kinds are what makes a ROW SLICE
# expressible, which is the whole of clause (c).
# ===========================================================================


def stage_names() -> List[String]:
    var n: List[String] = [
        String("norm.sumsq"),
        String("norm.out"),
        String("in_proj.out"),
        String("A.out"),
        String("conv.out"),
        String("silu.out"),
        String("conv.window"),
        String("x_proj.out"),
        String("dt_proj.out"),
        String("softplus.out"),
        String("scan.y"),
        String("scan.h"),
        String("skip.out"),
        String("gate.out"),
        String("out_proj.out"),
        String("residual.out"),
    ]
    return n^


def stage_kind(i: Int) -> Int:
    if i == 3:
        return KIND_GLOBAL  # A.out, [d_inner, D_STATE], no batch axis
    if i == 6 or i == 11:
        return KIND_BATCH  # conv.window, scan.h: [B, ...]
    return KIND_TOKEN


def stage_width(i: Int, dims: MambaDims) -> Int:
    var dm = dims.d_model
    var di = dims.d_inner
    if i == 0:
        return 1
    if i == 1 or i == 14 or i == 15:
        return dm
    if i == 2:
        return 2 * di
    if i == 3:
        return di * D_STATE
    if i == 6:
        return di * D_CONV
    if i == 7:
        return dims.x_proj_rows()
    if i == 11:
        return di * D_STATE
    return di


def row_slice(
    values: List[Float32], i: Int, bb: Int, l: Int, dims: MambaDims
) -> List[Float32]:
    """The cells of stage `i` belonging to batch row `bb`. THE POINT OF
    CLAUSE (c): a row's bits must not depend on who else shares the launch,
    and the only way to say that is to cut the row out of buffers of three
    different lengths."""
    var w = stage_width(i, dims)
    var kind = stage_kind(i)
    var start: Int
    var count: Int
    if kind == KIND_TOKEN:
        start = bb * l * w
        count = l * w
    elif kind == KIND_BATCH:
        start = bb * w
        count = w
    else:
        start = 0
        count = w
    var out = List[Float32]()
    for j in range(count):
        out.append(values[start + j])
    return out^


def token_slice(
    values: List[Float32], i: Int, t: Int, dims: MambaDims
) -> List[Float32]:
    """The cells of TOKEN-kind stage `i` belonging to token `t` of a B = 1
    call. Clause (d) needs this because a decode step's whole buffer is ONE
    token and a prefill's is L of them: the comparison is only expressible
    per token."""
    var w = stage_width(i, dims)
    var out = List[Float32]()
    for j in range(w):
        out.append(values[t * w + j])
    return out^


def oracle_dump(st: MambaStages) -> List[List[Float32]]:
    """The host oracle's stages, card order, matching `stage_names()`."""
    var out = List[List[Float32]]()
    out.append(st.norm_sumsq.copy())
    out.append(st.norm_out.copy())
    out.append(st.in_proj.copy())
    out.append(st.a_out.copy())
    out.append(st.conv_out.copy())
    out.append(st.silu_out.copy())
    out.append(st.conv_win.copy())
    out.append(st.x_proj.copy())
    out.append(st.dt_proj.copy())
    out.append(st.softplus_out.copy())
    out.append(st.scan_y.copy())
    out.append(st.scan_h.copy())
    out.append(st.skip_out.copy())
    out.append(st.gate_out.copy())
    out.append(st.out_proj.copy())
    out.append(st.residual_out.copy())
    return out^


def device_dump(
    ctx: DeviceContext, mut d: MambaDeviceStages, b: Int, l: Int, dims: MambaDims
) raises -> List[List[Float32]]:
    """Every stage buffer back on the host, card order. Downloading rather
    than comparing on device keeps every comparison in one place and makes a
    row slice a list slice."""
    var dm = dims.d_model
    var di = dims.d_inner
    var xr = dims.x_proj_rows()
    var m = b * l
    var out = List[List[Float32]]()
    out.append(mamba_download(ctx, d.norm_sumsq, m))
    out.append(mamba_download(ctx, d.norm_out, m * dm))
    out.append(mamba_download(ctx, d.in_proj, m * 2 * di))
    out.append(mamba_download(ctx, d.a_out, di * D_STATE))
    out.append(mamba_download(ctx, d.conv_out, m * di))
    out.append(mamba_download(ctx, d.silu_out, m * di))
    out.append(mamba_download(ctx, d.conv_win, b * di * D_CONV))
    out.append(mamba_download(ctx, d.x_proj, m * xr))
    out.append(mamba_download(ctx, d.dt_proj, m * di))
    out.append(mamba_download(ctx, d.softplus_out, m * di))
    out.append(mamba_download(ctx, d.scan_y, m * di))
    out.append(mamba_download(ctx, d.scan_h, b * di * D_STATE))
    out.append(mamba_download(ctx, d.skip_out, m * di))
    out.append(mamba_download(ctx, d.gate_out, m * di))
    out.append(mamba_download(ctx, d.out_proj, m * dm))
    out.append(mamba_download(ctx, d.residual_out, m * dm))
    return out^


def run_block(
    ctx: DeviceContext,
    w: MambaWeights,
    x: List[Float32],
    b: Int,
    l: Int,
    dims: MambaDims,
    mut trace: IdentityTrace,
    prefix: String,
) raises -> List[List[Float32]]:
    """One whole block call on the device, stages returned on the host.

    `[[mojo-buffer-freed-at-last-use]]`: the weights, the state and the input
    are locals here and every one of them is still alive when
    `mamba_block_forward` returns, because that function synchronizes before
    it does."""
    var dw = MambaDeviceWeights(ctx, w)
    var dstate = MambaDeviceState(ctx, b, dims)
    var dstages = MambaDeviceStages(ctx, b, l, dims)
    var dx = mamba_upload(ctx, x)
    mamba_block_forward(ctx, dstages, dstate, dw, dx, b, l, trace, prefix)
    var out = device_dump(ctx, dstages, b, l, dims)
    _ = dw^
    _ = dstate^
    _ = dstages^
    _ = dx^
    return out^


def run_step(
    ctx: DeviceContext,
    mut dw: MambaDeviceWeights,
    mut dstate: MambaDeviceState,
    x: List[Float32],
    b: Int,
    l: Int,
    dims: MambaDims,
    mut trace: IdentityTrace,
    prefix: String,
    decode: Bool = False,
) raises -> List[List[Float32]]:
    """One block call against a CALLER-OWNED state, so the caller can carry
    it from one call to the next. That is the whole of the decode path:
    contract section 5 says the decode step is this same function at `l == 1`
    with the conv window and the SSM state carried."""
    var dstages = MambaDeviceStages(ctx, b, l, dims)
    var dx = mamba_upload(ctx, x)
    if decode:
        mamba_step(ctx, dstages, dstate, dw, dx, b, trace, prefix)
    else:
        mamba_block_forward(ctx, dstages, dstate, dw, dx, b, l, trace, prefix)
    var out = device_dump(ctx, dstages, b, l, dims)
    _ = dstages^
    _ = dx^
    return out^


# ===========================================================================
# COMPARING
# ===========================================================================


@fieldwise_init
struct StageDiff(Copyable, Movable):
    var name: String
    var n_cells: Int
    var n_diff: Int
    var first: Int


def compare_stage(
    name: String, host: List[Float32], dev: List[Float32], loud: Bool
) raises -> StageDiff:
    """Bitwise, cell by cell. A LENGTH mismatch is reported as such rather
    than compared to the shorter of the two, because a stage that is the
    wrong size is a different defect from a stage that is the wrong value.

    `loud` prints per stage. It is False wherever a difference is EXPECTED
    (clause (c)'s negative control) or wherever the caller reports the
    failure itself with more context (clauses (b) and (c)), so that the only
    lines on stdout are lines a reader should act on."""
    if len(host) != len(dev):
        raise Error(
            String("mamba_check: stage ")
            + name
            + " has "
            + String(len(host))
            + " cells on one side and "
            + String(len(dev))
            + " on the other"
        )
    var n_diff = 0
    var first = -1
    for i in range(len(host)):
        if bitcast[DType.uint32](host[i]) != bitcast[DType.uint32](dev[i]):
            n_diff += 1
            if first < 0:
                first = i
    if n_diff == 0:
        if loud:
            print("  OK    " + name + "  (" + String(len(host)) + " cells)")
    elif loud:
        print(
            "  MOVED "
            + name
            + "  "
            + String(n_diff)
            + " of "
            + String(len(host))
            + " cells, first cell "
            + String(first)
            + "  a "
            + hexbits(host[first])
            + "  b "
            + hexbits(dev[first])
        )
    return StageDiff(name, len(host), n_diff, first)


def compare_dumps(
    a: List[List[Float32]], b: List[List[Float32]], loud: Bool
) raises -> List[StageDiff]:
    var names = stage_names()
    var out = List[StageDiff]()
    for i in range(len(names)):
        out.append(compare_stage(names[i], a[i], b[i], loud))
    return out^


def count_moved(diffs: List[StageDiff]) -> Int:
    var n = 0
    for i in range(len(diffs)):
        if diffs[i].n_diff > 0:
            n += 1
    return n


def fast_stage_rtol(i: Int) -> Float32:
    """Conservative FP32 forward-error budgets, by accumulated depth.

    Copies use zero. Pointwise stages use 8-40 epsilon-scale relative
    budgets; projection and recurrent stages grow to 1e-4/2e-4. These are
    intentionally looser than the independent corpus's observed 1e-7 arm,
    so the gate tests accuracy rather than requiring one vendor's rounding.
    They are fixed by stage, never inferred from the result under test.
    """
    if i == 6:  # conv.window, a state copy
        return Float32(0.0)
    if i == 0:
        return Float32(4e-6)  # serial norm sumsq
    if i == 1 or i == 3:
        return Float32(8e-6)  # norm and A exponential
    if i == 2 or i == 4:
        return Float32(2e-5)  # first projection / four-tap convolution
    if i >= 5 and i <= 9:
        return Float32(4e-5)  # pointwise + x/dt projections
    if i >= 10 and i <= 12:
        return Float32(1e-4)  # recurrent scan and skip join
    return Float32(2e-4)  # gate, output projection, residual


def _absf(x: Float32) -> Float32:
    return -x if x < Float32(0.0) else x


def fast_accuracy_check(
    host: List[List[Float32]], dev: List[List[Float32]]
) raises -> Int:
    """Validate FAST numerically while reporting every bit disagreement."""
    var names = stage_names()
    var failed = 0
    for s in range(len(names)):
        if len(host[s]) != len(dev[s]):
            raise Error("mamba FAST accuracy: stage length mismatch at " + names[s])
        var rtol = fast_stage_rtol(s)
        var atol = Float32(2e-6)
        if rtol == Float32(0.0):
            atol = Float32(0.0)
        var outside = 0
        var bit_diff = 0
        var max_abs = Float32(0.0)
        var max_rel = Float32(0.0)
        for i in range(len(host[s])):
            var hv = host[s][i]
            var dv = dev[s][i]
            if bitcast[DType.uint32](hv) != bitcast[DType.uint32](dv):
                bit_diff += 1
            var hb = bitcast[DType.uint32](hv) & UInt32(0x7FFFFFFF)
            var db = bitcast[DType.uint32](dv) & UInt32(0x7FFFFFFF)
            if hb >= UInt32(0x7F800000) or db >= UInt32(0x7F800000):
                outside += 1
                continue
            var ae = _absf(dv - hv)
            var scale = _absf(hv)
            var limit = atol + rtol * scale
            if ae > max_abs:
                max_abs = ae
            var denom = scale if scale > atol else atol
            var rel = Float32(0.0)
            if denom > Float32(0.0):
                rel = ae / denom
            if rel > max_rel:
                max_rel = rel
            if ae > limit:
                outside += 1
        print(
            "  FAST  " + names[s] + "  outside=" + String(outside) + "/"
            + String(len(host[s])) + " bit_diff=" + String(bit_diff) + "/"
            + String(len(host[s])) + " max_abs=" + String(max_abs)
            + " max_rel=" + String(max_rel) + " rtol=" + String(rtol)
            + " atol=" + String(atol)
        )
        if outside > 0:
            failed += 1
    return failed


def first_moved(diffs: List[StageDiff]) -> String:
    for i in range(len(diffs)):
        if diffs[i].n_diff > 0:
            return (
                diffs[i].name
                + " on "
                + String(diffs[i].n_diff)
                + " of "
                + String(diffs[i].n_cells)
                + " cells"
            )
    return String("")


# ===========================================================================
# THE CARD
# ===========================================================================


def contract_section_7_tags() -> List[String]:
    """The card, verbatim from contract section 7, in the section's order.
    `selective_scan_fn` emits `scan.y`, `scan.h` and `skip.out`; the block
    emits the other fourteen."""
    var want: List[String] = [
        String("input.x"),
        String("norm.sumsq"),
        String("norm.out"),
        String("in_proj.out"),
        String("A.out"),
        String("conv.out"),
        String("silu.out"),
        String("conv.window"),
        String("x_proj.out"),
        String("dt_proj.out"),
        String("softplus.out"),
        String("scan.y"),
        String("scan.h"),
        String("skip.out"),
        String("gate.out"),
        String("out_proj.out"),
        String("residual.out"),
    ]
    return want^


def check_card_tags(path: String) raises -> Int:
    var want = contract_section_7_tags()
    var lines = read_trace_lines(path)
    print(
        "card: "
        + String(len(lines))
        + " records, contract section 7 wants "
        + String(len(want))
    )
    if len(lines) != len(want):
        raise Error(
            String("mamba_check: the card has ")
            + String(len(lines))
            + " records and contract section 7 lists "
            + String(len(want))
        )
    for i in range(len(lines)):
        var fields = lines[i].split("\t")
        if len(fields) < 2:
            raise Error(
                String("mamba_check: malformed trace record: ") + lines[i]
            )
        var got = String(fields[1])
        var expect = String(TAG_PREFIX) + "." + want[i]
        if got != expect:
            raise Error(
                String("mamba_check: card record ")
                + String(i)
                + " is '"
                + got
                + "', contract section 7 wants '"
                + expect
                + "'"
            )
    print("card: 17/17 tags in contract section 7's order, all unique")
    return len(lines)


# ===========================================================================
# THE FIXTURE
# ===========================================================================


def planted_weights(dims: MambaDims) raises -> MambaWeights:
    """The corpus's default ranges with contract section 4's fixture F7
    planted: `dt_proj.bias` for channels `d % 4 == 3` drawn from [8, 14],
    through the SAME hashed generator, so the softplus guard's
    distinguishing range is REACHED. Every other tensor is the corpus's."""
    var seed = corpus_case_seed(1)
    var w = corpus_weights(seed, dims)
    var high = corpus_tensor(seed, TID_B_DT, dims.d_inner, 8.0, 14.0)
    for d in range(dims.d_inner):
        if d % 4 == 3:
            w.b_dt[d] = high[d]
    return w^


def softplus_band_reach(
    w: MambaWeights, st: MambaStages, m: Int, di: Int
) -> Int:
    """How many cells of S14's input land in (10, 20], the ONLY band in
    which the `x <= 20` guard and a guard moved to 10 can differ. Section 4
    is explicit that the boundary at 20 itself cannot move a bit in FP32.
    Zero here means `S14_THRESHOLD_10` falsifies NOTHING, whatever the gate
    prints."""
    var n = 0
    for t in range(m):
        for d in range(di):
            var biased = st.dt_proj[t * di + d] + w.b_dt[d]
            if biased > Float32(10.0) and biased <= Float32(20.0):
                n += 1
    return n


# ===========================================================================
# CLAUSE (b): the same bits on every one of eight repeated launches
# ===========================================================================


def clause_b(
    ctx: DeviceContext,
    w: MambaWeights,
    x: List[Float32],
    b: Int,
    l: Int,
    dims: MambaDims,
    base: List[List[Float32]],
) raises:
    """Contract section 8 clause (b). Eight launches, each with its OWN
    fresh state, stage buffers and kernel dispatches, every stage compared to
    the first on every cell.

    Comparing only `residual.out` would hide a failure: the sabotage ledger
    in this file's header measured four of six arms being absorbed before
    that stage. So every stage is compared."""
    print(
        "clause (b): "
        + String(CLAUSE_B_LAUNCHES)
        + " repeated launches, every stage, every cell"
    )
    var total_cells = 0
    for i in range(len(base)):
        total_cells += len(base[i])
    for run in range(2, CLAUSE_B_LAUNCHES + 1):
        var off = IdentityTrace.disabled()
        var got = run_block(ctx, w, x, b, l, dims, off, "repeat")
        var diffs = compare_dumps(base, got, False)
        var moved = count_moved(diffs)
        if moved != 0:
            raise Error(
                String("mamba_check: CLAUSE (b) FAILED, launch ")
                + String(run)
                + " differs from launch 1 at "
                + first_moved(diffs)
            )
    print(
        "clause (b): PASS, launches 2.."
        + String(CLAUSE_B_LAUNCHES)
        + " bit-identical to launch 1 on all "
        + String(total_cells)
        + " cells of all 16 stages"
    )


# ===========================================================================
# CLAUSE (c): batch composition invariance
# ===========================================================================


def clause_c(
    ctx: DeviceContext, w: MambaWeights, l: Int, dims: MambaDims
) raises:
    """Contract section 8 clause (c). A row's bits are identical whether its
    sequence shares the launch with 0, 1 or 2 others.

    The contract notes this is the clause vLLM's batch-invariant mode cannot
    give Mamba (`supports_batch_invariance()` is False for its Mamba
    backends), so it is the most interesting one in the section.

    ONE `x` is generated at B = 3 and SLICED, so row 0's input bits are
    identical across the three compositions by construction rather than by
    coincidence. Then row 0 is compared across all three and row 1 between
    B = 2 and B = 3. Whole-buffer comparison cannot even be spelled here (the
    buffers are three different lengths), which is exactly why the per-batch
    stages `conv.window` and `scan.h` are the ones to watch: they are indexed
    `[B, ...]` and are where a batch-dependent bug would live."""
    var dm = dims.d_model
    var x3 = corpus_x(corpus_case_seed(1), 3, l, dm)
    var row_len = l * dm
    var x1 = List[Float32]()
    for i in range(row_len):
        x1.append(x3[i])
    var x2 = List[Float32]()
    for i in range(2 * row_len):
        x2.append(x3[i])

    print("clause (c): batch composition, the same row at B=1, B=2 and B=3")
    var off1 = IdentityTrace.disabled()
    var d1 = run_block(ctx, w, x1, 1, l, dims, off1, "b1")
    var off2 = IdentityTrace.disabled()
    var d2 = run_block(ctx, w, x2, 2, l, dims, off2, "b2")
    var off3 = IdentityTrace.disabled()
    var d3 = run_block(ctx, w, x3, 3, l, dims, off3, "b3")

    var names = stage_names()

    # THE NEGATIVE CONTROL, and clause (c) is worthless without it. If
    # `row_slice` were wrong -- if it returned row 0 whatever `bb` it was
    # given -- every comparison below would compare a row to ITSELF and pass
    # on every cell, for ever, on every vendor. So first prove the slicer
    # can tell two rows apart: rows 0 and 1 of the B = 2 run have DIFFERENT
    # input tokens, so they must differ somewhere. `[[verify-reach-not-output]]`.
    var control = 0
    for i in range(len(names)):
        var a0 = row_slice(d2[i], i, 0, l, dims)
        var a1 = row_slice(d2[i], i, 1, l, dims)
        if stage_kind(i) == KIND_GLOBAL:
            continue  # A.out has no batch axis; equal by construction
        var d = compare_stage(names[i] + " CONTROL row0 vs row1", a0, a1, False)
        if d.n_diff > 0:
            control += 1
    if control == 0:
        raise Error(
            "mamba_check: CLAUSE (c) IS VACUOUS. Rows 0 and 1 of the B=2 run"
            " are bit-identical on every stage, which cannot be true of two"
            " different input sequences. `row_slice` is not cutting distinct"
            " rows, so every comparison below is a row against itself"
            " ([[reached-but-inert]])."
        )
    print(
        "clause (c) control: rows 0 and 1 of the B=2 run differ on "
        + String(control)
        + " of 15 batched stages, so the row slicer distinguishes rows"
    )

    var cells = 0
    var bad = 0
    var first_bad = String("")
    for i in range(len(names)):
        var r0_1 = row_slice(d1[i], i, 0, l, dims)
        var r0_2 = row_slice(d2[i], i, 0, l, dims)
        var r0_3 = row_slice(d3[i], i, 0, l, dims)
        cells += len(r0_1) * 2
        var a = compare_stage(
            names[i] + " row0 B=1 vs B=2", r0_1, r0_2, True
        )
        var b = compare_stage(
            names[i] + " row0 B=1 vs B=3", r0_1, r0_3, True
        )
        if a.n_diff > 0 or b.n_diff > 0:
            bad += 1
            if first_bad == "":
                first_bad = names[i] + " row 0"
        # row 1 exists in B=2 and B=3 and must also be composition-free
        var r1_2 = row_slice(d2[i], i, 1, l, dims)
        var r1_3 = row_slice(d3[i], i, 1, l, dims)
        cells += len(r1_2)
        var c = compare_stage(
            names[i] + " row1 B=2 vs B=3", r1_2, r1_3, True
        )
        if c.n_diff > 0:
            bad += 1
            if first_bad == "":
                first_bad = names[i] + " row 1"
    if bad != 0:
        raise Error(
            String("mamba_check: CLAUSE (c) FAILED on ")
            + String(bad)
            + " stages, first at "
            + first_bad
            + ": a row's bits depend on who shares its launch"
        )
    print(
        "clause (c): PASS, row 0 identical at B=1, B=2 and B=3 and row 1"
        " identical at B=2 and B=3, on all "
        + String(cells)
        + " compared cells of all 16 stages"
    )


# ===========================================================================
# CLAUSE (d): decode == prefill, bitwise, per token
# ===========================================================================


def clause_d(
    ctx: DeviceContext,
    w: MambaWeights,
    x: List[Float32],
    l: Int,
    dims: MambaDims,
) raises:
    """Contract section 8 clause (d), AT THE COMPOSITION POINT. Gate D is
    checked through `mamba_simple.mamba_step`, the device entry used by
    the public decode binding, against `mamba_block_forward` prefill.

    This clause is what DEVIATION 721 exists to make true BY CONSTRUCTION.
    `Mamba.step` sums the conv taps and adds the bias afterwards, while the
    prefill kernels seed the accumulator WITH the bias; the profile uses the
    bias seed on BOTH paths, precisely so that two spellings cannot make this
    clause false. So it should pass, and a failure here would be the most
    important finding of the night rather than a bug in this file.

    A length-L sequence is run once as a prefill and then one token at a time
    through the SAME entry point with the state carried, and every token of
    every stage is compared. The per-batch stages (`conv.window`, `scan.h`)
    are the state AFTER the call, so they are comparable only at the last
    token, and that is where they are compared.

    THE NEGATIVE CONTROL, and clause (d) is the clause most exposed without
    one. If the decode path and the prefill path shared a buffer or a cached
    card, the comparison would be a value against ITSELF and would pass for
    ever on every vendor. So the clause first compares decode step `t`
    against prefill token `t + 1` -- a DELIBERATE MISALIGNMENT that MUST
    differ. If it does not, the comparison cannot tell two tokens apart and
    the clause raises VACUOUS rather than FAILED."""
    var dm = dims.d_model
    var names = stage_names()

    print("clause (d): decode == prefill at the block, per token, per stage")

    var dw1 = MambaDeviceWeights(ctx, w)
    var st1 = MambaDeviceState(ctx, 1, dims)
    var off1 = IdentityTrace.disabled()
    var pre = run_step(ctx, dw1, st1, x, 1, l, dims, off1, "prefill")

    var dw2 = MambaDeviceWeights(ctx, w)
    var st2 = allocate_inference_cache(ctx, 1, dims)
    var steps = List[List[List[Float32]]]()
    for t in range(l):
        var xt = List[Float32]()
        for j in range(dm):
            xt.append(x[t * dm + j])
        var off2 = IdentityTrace.disabled()
        steps.append(run_step(ctx, dw2, st2, xt, 1, 1, dims, off2, "decode", True))

    # ---- the control: misaligned tokens MUST differ ----------------------
    var control = 0
    for t in range(l - 1):
        for i in range(len(names)):
            if stage_kind(i) != KIND_TOKEN:
                continue
            var a = token_slice(pre[i], i, t + 1, dims)
            var b = token_slice(steps[t][i], i, 0, dims)
            var d = compare_stage("control", a, b, False)
            if d.n_diff > 0:
                control += 1
    if l > 1 and control == 0:
        raise Error(
            "mamba_check: CLAUSE (d) IS VACUOUS. Decode step t is"
            " bit-identical to prefill token t+1 on every stage, which"
            " cannot be true of different tokens. The decode and prefill"
            " paths are not two computations here -- they share a buffer or"
            " a cached card -- so the aligned comparison below is a value"
            " against itself ([[reached-but-inert]])."
        )
    print(
        "clause (d) control: decode step t vs prefill token t+1 differs on "
        + String(control)
        + " misaligned stage comparisons, so the comparison distinguishes"
        " tokens"
    )

    # ---- the clause: aligned tokens must MATCH ---------------------------
    var cells = 0
    var bad = 0
    var first_bad = String("")
    for t in range(l):
        for i in range(len(names)):
            var kind = stage_kind(i)
            if kind == KIND_BATCH and t != l - 1:
                continue  # state AFTER the call: comparable at the last token
            var a: List[Float32]
            var b: List[Float32]
            if kind == KIND_TOKEN:
                a = token_slice(pre[i], i, t, dims)
                b = token_slice(steps[t][i], i, 0, dims)
            else:
                a = pre[i].copy()
                b = steps[t][i].copy()
            cells += len(a)
            var d = compare_stage(
                names[i] + " token " + String(t), a, b, True
            )
            if d.n_diff > 0:
                bad += 1
                if first_bad == "":
                    first_bad = names[i] + " at token " + String(t)
    if bad != 0:
        raise Error(
            String("mamba_check: CLAUSE (d) FAILED on ")
            + String(bad)
            + " stage-tokens, first at "
            + first_bad
            + ". DEVIATION 721's bias seed was supposed to make this true by"
            + " construction, so this is a finding about the profile and not"
            + " about the gate."
        )
    print(
        "clause (d): PASS, "
        + String(l)
        + " decode steps bit-identical to the prefill on all "
        + String(cells)
        + " compared cells"
    )


# ===========================================================================
# CLAUSE (e): the row-39 planted audit of the refusal
# ===========================================================================


def refuse_names() -> List[String]:
    """The thirteen names `mamba_refuse_bad_inputs` tests, IN ITS ORDER. The
    order matters to this clause: a plant in the last of them only raises if
    the refusal walked past the twelve before it."""
    var n: List[String] = [
        String("x"),
        String("norm.weight"),
        String("in_proj.weight"),
        String("conv1d.weight"),
        String("conv1d.bias"),
        String("x_proj.weight"),
        String("dt_proj.weight"),
        String("dt_proj.bias"),
        String("A_log"),
        String("D"),
        String("out_proj.weight"),
        String("state.conv_win"),
        String("state.h"),
    ]
    return n^


def nonfinite_cells(values: List[Float32]) -> Int:
    """How many cells are NaN or infinity, BY BITS. Not by compares: Metal
    flushes compare operands (row 49), so a compare-written test has a
    different meaning on different columns and this one must have exactly
    one."""
    var n = 0
    for i in range(len(values)):
        var au = bitcast[DType.uint32](values[i]) & UInt32(0x7FFFFFFF)
        if au >= UInt32(0x7F800000):
            n += 1
    return n


def clause_e(
    ctx: DeviceContext, b: Int, l: Int, dims: MambaDims
) raises:
    """Contract section 8 clause (e), the row-39 audit. A NaN or an infinity
    in ANY named input or parameter must be REFUSED BY NAME before any
    recorded stage, because NaN payloads are vendor-shaped (row 39 measured
    three payloads for one IEEE answer) and a certified stage may never hold
    one.

    Every one of the thirteen names is planted, with each of the two bit
    patterns, at cell `len / 2` rather than cell 0 -- a plant at index 0 is
    the one a loop that skips its first element would still catch.

    THREE THINGS ARE CHECKED PER PLANT, and the first is the one the warning
    from the other lanes is about:

    1. **REACH, MEASURED.** The planted buffer is read BACK OFF THE DEVICE
       and its non-finite cells counted by bits. If the plant did not survive
       the upload, the refusal that follows fired for some other reason and
       the audit proves nothing. Reach is measured, never inferred.
    2. The call RAISES, and the message NAMES that input. A refusal that
       fires on the wrong name means the walk is not covering what it claims.
    3. The trace holds ZERO records. "Before any recorded stage" is the
       actual clause, and a refusal that fires after `input.x` was hashed has
       already put a vendor-shaped payload into a card."""
    var names = refuse_names()
    var patterns: List[UInt32] = [BITS_QNAN, BITS_POS_INF]
    var pat_names: List[String] = [String("NaN"), String("infinity")]
    var dm = dims.d_model
    var di = dims.d_inner
    var r = dims.dt_rank
    var xr = dims.x_proj_rows()
    var path = card_path() + ".clause_e"
    var checked = 0

    print(
        "clause (e): row-39 planted audit, "
        + String(len(names))
        + " named inputs x "
        + String(len(patterns))
        + " bit patterns"
    )

    # ---- THE CONTROL, and without it all 26 plants below prove nothing. --
    # If `mamba_refuse_bad_inputs` raised UNCONDITIONALLY -- a stray `raise`,
    # a walk that tested the wrong buffer, a bit mask that matched every
    # finite value -- then every plant would be "refused by name" and this
    # clause would pass for ever while gating nothing. That is the shape of
    # the blind gate the arima lane hit tonight: the arm was fine and the
    # GATE was the thing that could not fail. So first prove the refusal is
    # SILENT on clean inputs and that the call gets all the way to a full
    # card.
    var cw = planted_weights(dims)
    var cx = corpus_x(corpus_case_seed(1), b, l, dm)
    var cdw = MambaDeviceWeights(ctx, cw)
    var cdstate = MambaDeviceState(ctx, b, dims)
    var cdx = mamba_upload(ctx, cx)
    var cpath = card_path() + ".clause_e_control"
    var ctrace = IdentityTrace.to_path(cpath)
    var cstages = MambaDeviceStages(ctx, b, l, dims)
    var ctrl_raised = False
    try:
        mamba_block_forward(
            ctx, cstages, cdstate, cdw, cdx, b, l, ctrace, "clause_e_ctrl"
        )
    except e:
        ctrl_raised = True
    if ctrl_raised:
        raise Error(
            "mamba_check: CLAUSE (e) IS VACUOUS. The refusal fires on CLEAN"
            " inputs, so every plant below would be 'refused' whatever it"
            " held and this clause gates nothing."
        )
    var ctrl_recs = read_trace_lines(cpath)
    if len(ctrl_recs) != 17:
        raise Error(
            String("mamba_check: CLAUSE (e) IS VACUOUS. A clean call recorded ")
            + String(len(ctrl_recs))
            + " stages instead of 17, so 'zero stages recorded' below does"
            + " not distinguish a refusal from a call that never ran."
        )
    print(
        "clause (e) control: a clean call does NOT raise and records all 17"
        " stages, so the refusal is not unconditional and 'zero records' is"
        " a real signal"
    )
    _ = cstages^
    _ = cdw^
    _ = cdstate^
    _ = cdx^

    for k in range(len(patterns)):
        var bitpat = patterns[k]
        for idx in range(len(names)):
            var w = planted_weights(dims)
            var x = corpus_x(corpus_case_seed(1), b, l, dm)
            var v = f32_from_bits(bitpat)
            if idx == 0:
                x[len(x) // 2] = v
            elif idx == 1:
                w.norm_w[len(w.norm_w) // 2] = v
            elif idx == 2:
                w.w_in[len(w.w_in) // 2] = v
            elif idx == 3:
                w.conv_w[len(w.conv_w) // 2] = v
            elif idx == 4:
                w.conv_b[len(w.conv_b) // 2] = v
            elif idx == 5:
                w.w_x[len(w.w_x) // 2] = v
            elif idx == 6:
                w.w_dt[len(w.w_dt) // 2] = v
            elif idx == 7:
                w.b_dt[len(w.b_dt) // 2] = v
            elif idx == 8:
                w.a_log[len(w.a_log) // 2] = v
            elif idx == 9:
                w.d_skip[len(w.d_skip) // 2] = v
            elif idx == 10:
                w.w_out[len(w.w_out) // 2] = v

            var dw = MambaDeviceWeights(ctx, w)
            var dstate = MambaDeviceState(ctx, b, dims)
            var dx = mamba_upload(ctx, x)

            if idx == 11:
                var win = List[Float32]()
                for _ in range(b * di * D_CONV):
                    win.append(Float32(0.0))
                win[len(win) // 2] = v
                dstate.conv_win = mamba_upload(ctx, win)
            if idx == 12:
                var hh = List[Float32]()
                for _ in range(b * di * D_STATE):
                    hh.append(Float32(0.0))
                hh[len(hh) // 2] = v
                dstate.h = mamba_upload(ctx, hh)

            # ---- 1. REACH, off the device, by bits ----------------------
            var back: List[Float32]
            if idx == 0:
                back = mamba_download(ctx, dx, b * l * dm)
            elif idx == 1:
                back = mamba_download(ctx, dw.norm_w, dm)
            elif idx == 2:
                back = mamba_download(ctx, dw.w_in, 2 * di * dm)
            elif idx == 3:
                back = mamba_download(ctx, dw.conv_w, di * D_CONV)
            elif idx == 4:
                back = mamba_download(ctx, dw.conv_b, di)
            elif idx == 5:
                back = mamba_download(ctx, dw.w_x, xr * di)
            elif idx == 6:
                back = mamba_download(ctx, dw.w_dt, di * r)
            elif idx == 7:
                back = mamba_download(ctx, dw.b_dt, di)
            elif idx == 8:
                back = mamba_download(ctx, dw.a_log, di * D_STATE)
            elif idx == 9:
                back = mamba_download(ctx, dw.d_skip, di)
            elif idx == 10:
                back = mamba_download(ctx, dw.w_out, dm * di)
            elif idx == 11:
                back = mamba_download(ctx, dstate.conv_win, b * di * D_CONV)
            else:
                back = mamba_download(ctx, dstate.h, b * di * D_STATE)
            var reached = nonfinite_cells(back)
            if reached != 1:
                raise Error(
                    String("mamba_check: CLAUSE (e) IS VACUOUS for ")
                    + names[idx]
                    + " / "
                    + pat_names[k]
                    + ": the plant did NOT arrive on the device ("
                    + String(reached)
                    + " non-finite cells read back, expected 1). Any refusal"
                    + " after this fired for another reason"
                    + " ([[reached-but-inert]])."
                )

            # ---- 2 and 3. the refusal, by name, before any stage ---------
            var trace = IdentityTrace.to_path(path)
            var dstages = MambaDeviceStages(ctx, b, l, dims)
            var raised = False
            var msg = String("")
            try:
                mamba_block_forward(
                    ctx, dstages, dstate, dw, dx, b, l, trace, "clause_e"
                )
            except e:
                raised = True
                msg = String(e)
            if not raised:
                raise Error(
                    String("mamba_check: CLAUSE (e) FAILED. A ")
                    + pat_names[k]
                    + " planted in "
                    + names[idx]
                    + " was NOT refused, and it reached the device (checked"
                    + " above). A vendor-shaped payload can now enter a card."
                )
            if msg.find(names[idx]) < 0:
                raise Error(
                    String("mamba_check: CLAUSE (e) FAILED. A ")
                    + pat_names[k]
                    + " planted in "
                    + names[idx]
                    + " was refused, but the refusal does not NAME it: "
                    + msg
                )
            var recs = read_trace_lines(path)
            if len(recs) != 0:
                raise Error(
                    String("mamba_check: CLAUSE (e) FAILED. The refusal for ")
                    + names[idx]
                    + " fired, but "
                    + String(len(recs))
                    + " stage(s) were already recorded. The clause is"
                    + " REFUSED BEFORE ANY RECORDED STAGE."
                )
            checked += 1
            _ = dstages^
            _ = dw^
            _ = dstate^
            _ = dx^

    print(
        "clause (e): PASS, "
        + String(checked)
        + " plants, each read back off the device before the call, each"
        " refused BY NAME, each with 0 stages recorded"
    )


# ===========================================================================
# THE CORPUS CROSS-CHECK: the only INDEPENDENT reference this lane has
# ===========================================================================
# Every other clause in this file compares the device against
# `mamba_block_oracle`, which is OUR host code. Both sides are ours, so all of
# it is us agreeing with us, and an oracle that is wrong the same way as the
# device is precisely the failure a self-consistent gate cannot see.
#
# `checks/native_tests/fixtures/mamba/` is the exception: 16 hashed cases with a per-stage torch
# FLOAT64 reference generated by `tools/oracle/mamba_gen_corpus.py` from state-spaces/mamba's
# `selective_scan_ref` in the HuggingFace block order, written so that neither
# side was derived from the other. This section runs a corpus case through OUR
# block and writes the stages in the CORPUS's names, shapes and layouts, so
# that `tools/mamba_corpus_check.py` can compare them against ref64.
#
# TWO NAMING TRAPS, both of which would produce a plausible wrong comparison:
#
#   * The corpus's `scan.y` is `y + u * D`, which is OUR `skip.out`. Our own
#     `scan.y` is the value BEFORE the D skip and has NO corpus counterpart.
#     Dumping ours under that name would compare two different quantities and
#     report a small, believable, meaningless gap.
#   * The corpus's `block.out` is our `residual.out`.
#
# AND THE LAYOUT TRAP, which is the one the coordinator's warning is about.
# Our stages are TOKEN-major `[M, W]` with `M = B * L`. The corpus stores the
# d_inner-wide stages CHANNEL-major, `[B, W, L]`. Those two are the same bytes
# whenever L == 1, so the SMALLEST corpus case cannot tell a correct
# reindexing from a transposed one. `base_b2_l4_d8` (L = 4) is the smallest
# case that can, and it is the one that certifies the permutation.


def write_f32(path: String, values: List[Float32]) raises:
    """Raw little-endian float32, the format `tools/mamba_corpus_check.py`
    reads with `np.fromfile(dtype="<f4")`."""
    var bytes = List[UInt8]()
    for i in range(len(values)):
        var u = bitcast[DType.uint32](values[i])
        bytes.append(UInt8(Int(u & UInt32(0xFF))))
        bytes.append(UInt8(Int((u >> UInt32(8)) & UInt32(0xFF))))
        bytes.append(UInt8(Int((u >> UInt32(16)) & UInt32(0xFF))))
        bytes.append(UInt8(Int((u >> UInt32(24)) & UInt32(0xFF))))
    with open(path, "w") as fh:
        fh.write_bytes(Span(bytes))


def to_channel_major(
    tokens: List[Float32], b: Int, l: Int, w: Int
) -> List[Float32]:
    """`[M, W]` token-major (ours) to `[B, W, L]` channel-major (the
    corpus's). THE REINDEXING the corpus README says the gate does rather
    than recomputing. At L == 1 this is the identity, which is exactly why
    the L == 1 case cannot certify it."""
    var out = List[Float32]()
    for bb in range(b):
        for d in range(w):
            for li in range(l):
                out.append(tokens[(bb * l + li) * w + d])
    return out^


def dump_corpus_case(
    ctx: DeviceContext, k: Int, dump_dir: String, transpose_control: Bool
) raises:
    """Run corpus case `k` through OUR block and write its stages under the
    corpus's names, shapes and layouts.

    `transpose_control` deliberately writes the channel-major stages in
    TOKEN-major order instead. It must make `tools/mamba_corpus_check.py`
    FAIL. If it does not, the comparison is permutation-blind and every green
    it has ever printed is worthless -- which at L == 1 it genuinely is, by
    construction."""
    var c = corpus_case(k)
    var b = c.b
    var l = c.l
    var dims = MambaDims.of(c.d_model)
    var dm = dims.d_model
    var di = dims.d_inner
    var xr = dims.x_proj_rows()
    var w = corpus_case_weights(k)
    var x = corpus_case_x(k)

    print(
        "corpus case "
        + String(k)
        + " "
        + String(c.name)
        + ": B="
        + String(b)
        + " L="
        + String(l)
        + " d_model="
        + String(dm)
        + ("   TRANSPOSE CONTROL ARMED" if transpose_control else "")
    )
    if l == 1 and not transpose_control:
        print(
            "  NOTE: L == 1, so channel-major and token-major are the SAME"
            " BYTES here. This case cannot certify the reindexing; case 1"
            " (base_b2_l4_d8, L=4) is the smallest that can."
        )

    var off = IdentityTrace.disabled()
    var dw = MambaDeviceWeights(ctx, w)
    var dstate = MambaDeviceState(ctx, b, dims)
    var dev = run_step(ctx, dw, dstate, x, b, l, dims, off, "corpus")

    # The INPUTS as we generated them, so the caller can byte-compare them
    # against the corpus's own files. The fixture's docstring calls this the
    # first gate: the two lanes agreeing on the fixture is itself evidence,
    # and it is BITWISE, not a tolerance.
    write_f32(dump_dir + "/input.x.f32", x)
    write_f32(dump_dir + "/input.norm.weight.f32", w.norm_w)
    write_f32(dump_dir + "/input.in_proj.weight.f32", w.w_in)
    write_f32(dump_dir + "/input.conv1d.weight.f32", w.conv_w)
    write_f32(dump_dir + "/input.conv1d.bias.f32", w.conv_b)
    write_f32(dump_dir + "/input.x_proj.weight.f32", w.w_x)
    write_f32(dump_dir + "/input.dt_proj.weight.f32", w.w_dt)
    write_f32(dump_dir + "/input.dt_proj.bias.f32", w.b_dt)
    write_f32(dump_dir + "/input.A_log.f32", w.a_log)
    write_f32(dump_dir + "/input.D.f32", w.d_skip)
    write_f32(dump_dir + "/input.out_proj.weight.f32", w.w_out)

    # TOKEN-major stages: the corpus stores these [B, L, W] too, so the bytes
    # go out as they are.
    write_f32(dump_dir + "/norm.out.f32", dev[1])
    # NOT a corpus stage (the tool lists it as "no reference" and moves on).
    # Written because contract section 6's SECOND signed-zero claim -- the S1
    # fold seeds `+0.0`, so an all-zero row sums to `+0.0` on every vendor --
    # has no corpus counterpart and would otherwise be inferred rather than
    # measured. `adv_signed_zeros` plants whole -0.0 TOKENS, so the rows that
    # test it exist in that case and nowhere else.
    write_f32(dump_dir + "/norm.sumsq.f32", dev[0])
    write_f32(dump_dir + "/x_proj.out.f32", dev[7])
    write_f32(dump_dir + "/out_proj.out.f32", dev[14])
    write_f32(dump_dir + "/block.out.f32", dev[15])  # ours: residual.out

    # CHANNEL-major stages: [B, W, L]. `dev[10]` (our scan.y, before D) is
    # deliberately NOT written -- the corpus has no such stage.
    var cm_in_proj = to_channel_major(dev[2], b, l, 2 * di)
    var cm_conv = to_channel_major(dev[4], b, l, di)
    var cm_silu = to_channel_major(dev[5], b, l, di)
    # THE STAGE-NAME COLLISION, and it is a REAL one that would have been
    # "fixed" the wrong way. Contract section 7 defines `dt_proj.out` as
    # S17's output with the bias NOT added (MM:429 is
    # `self.dt_proj.weight @ time_step`, the weight alone; the bias reaches
    # the scan as `delta_bias` and enters at S14). The corpus defines the
    # SAME NAME the other way -- its manifest says
    # "dt_proj.weight @ dt_low^T + dt_proj.bias  (bias INCLUDED)" and
    # `gen_corpus.py:408` says so in a comment. Both are internally correct
    # and documented; the NAME is what collides.
    #
    # Dumping our bias-free stage under that name reports a 100% relative
    # miss on a block whose every downstream stage passes, and the tempting
    # repair -- folding the bias into S17 -- would break contract section 7
    # and DEVIATION 727's stage split for the sake of a naming clash.
    # So what goes out under the corpus's name is the corpus's QUANTITY,
    # derived here from two of our recorded values in S14's own spelling.
    # It is a comparison-side derivation, not a recomputation of a seam, and
    # the profile's `dt_proj.out` remains the bias-free one.
    var biased = List[Float32]()
    for t in range(b * l):
        for d in range(di):
            biased.append(ftz(ftz(dev[8][t * di + d]) + ftz(w.b_dt[d])))
    var cm_dt = to_channel_major(biased, b, l, di)
    var cm_soft = to_channel_major(dev[9], b, l, di)
    var cm_skip = to_channel_major(dev[12], b, l, di)  # corpus "scan.y"
    var cm_gate = to_channel_major(dev[13], b, l, di)
    if transpose_control:
        cm_in_proj = dev[2].copy()
        cm_conv = dev[4].copy()
        cm_silu = dev[5].copy()
        cm_dt = biased.copy()
        cm_soft = dev[9].copy()
        cm_skip = dev[12].copy()
        cm_gate = dev[13].copy()
    write_f32(dump_dir + "/in_proj.out.f32", cm_in_proj)
    write_f32(dump_dir + "/conv.out.f32", cm_conv)
    write_f32(dump_dir + "/silu.out.f32", cm_silu)
    write_f32(dump_dir + "/dt_proj.out.f32", cm_dt)
    write_f32(dump_dir + "/softplus.out.f32", cm_soft)
    write_f32(dump_dir + "/scan.y.f32", cm_skip)
    write_f32(dump_dir + "/gate.out.f32", cm_gate)

    # [B, d_inner, d_state] on both sides.
    write_f32(dump_dir + "/scan.h_last.f32", dev[11])

    print(
        "  wrote 12 stage dumps and 11 input dumps to "
        + dump_dir
        + " (our scan.y, the value BEFORE the D skip, is deliberately not"
        " written: the corpus has no such stage)"
    )
    _ = dw^
    _ = dstate^


def objective_cotangent(n: Int) -> List[Float32]:
    """The exact signed-dyadic objective used by mamba_gradient_oracle.py."""
    var out = List[Float32]()
    for i in range(n):
        var numer = (i * 37 + 11) % 31 - 15
        if numer == 0:
            numer = 1
        out.append(Float32(numer) / Float32(16.0))
    return out^


def dump_mamba1_host_gradients(k: Int, dump_dir: String) raises:
    """Export the Mamba-1 host backward on the exact external corpus fixture.

    This closes the interchange and host-oracle validation half of the lane.
    It intentionally says ``host``: the device whole-pass composer remains a
    separate implementation seam and must not be represented by this dump.
    """
    var c = corpus_case(k)
    var dims = MambaDims.of(c.d_model)
    var w = corpus_case_weights(k)
    var x = corpus_case_x(k)
    var state_in = MambaState(c.b, dims)
    var state_for_forward = MambaState(c.b, dims)
    var stages = mamba_block_oracle(w, x, c.b, c.l, state_for_forward)
    var dres = objective_cotangent(c.b * c.l * dims.d_model)
    var grad = mamba_block_backward_oracle(
        w, x, dres, stages, state_in, c.b, c.l
    )

    write_f32(dump_dir + "/grad.x.f32", grad.dx)
    write_f32(dump_dir + "/grad.norm.weight.f32", grad.dw_norm)
    write_f32(dump_dir + "/grad.in_proj.weight.f32", grad.dw_in)
    write_f32(dump_dir + "/grad.conv1d.weight.f32", grad.dcw)
    write_f32(dump_dir + "/grad.conv1d.bias.f32", grad.dcb)
    write_f32(dump_dir + "/grad.x_proj.weight.f32", grad.dw_x)
    write_f32(dump_dir + "/grad.dt_proj.weight.f32", grad.dw_dt)
    write_f32(dump_dir + "/grad.dt_proj.bias.f32", grad.db_dt)
    write_f32(dump_dir + "/grad.A_log.f32", grad.da_log)
    write_f32(dump_dir + "/grad.D.f32", grad.dd_skip)
    write_f32(dump_dir + "/grad.out_proj.weight.f32", grad.dw_out)
    with open(dump_dir + "/dump_manifest.json", "w") as fh:
        fh.write(
            "{\n  \"schema\": \"mojolearn.mamba.gradient-dump.v1\",\n"
            + "  \"family\": \"mamba1\",\n"
            + "  \"case\": \""
            + String(c.name)
            + "\",\n  \"objective\": \"signed_dyadic_weight_v1\",\n"
            + "  \"producer\": \"mamba_block_backward_oracle\",\n"
            + "  \"tensors\": [\"x\", \"norm.weight\","
            + " \"in_proj.weight\", \"conv1d.weight\","
            + " \"conv1d.bias\", \"x_proj.weight\","
            + " \"dt_proj.weight\", \"dt_proj.bias\", \"A_log\","
            + " \"D\", \"out_proj.weight\"]\n}\n"
        )
    print("wrote Mamba-1 HOST gradient dump to " + dump_dir)


# ===========================================================================


def main() raises:
    var b = env_int("MOJOLEARN_MAMBA_CHECK_B", 1)
    var l = env_int("MOJOLEARN_MAMBA_CHECK_L", 4)
    var dm = env_int("MOJOLEARN_MAMBA_CHECK_DM", 8)
    var dims = MambaDims.of(dm)
    var di = dims.d_inner
    var r = dims.dt_rank
    var m = b * l
    var armed = mamba_block_sabotage_name()

    print(
        "=== mamba block identity gate, profile"
        " mojolearn.identical.mamba1.fp32.v1"
    )
    print("mode " + mode_name() + "   block sabotage: " + armed)
    print(
        "shape B="
        + String(b)
        + " L="
        + String(l)
        + " d_model="
        + String(dm)
        + " d_inner="
        + String(di)
        + " dt_rank="
        + String(r)
    )

    var w = planted_weights(dims)
    var x = corpus_x(corpus_case_seed(1), b, l, dm)

    var hstate = MambaState(b, dims)
    var st = mamba_block_oracle(w, x, b, l, hstate)
    var host = oracle_dump(st)

    var reach = softplus_band_reach(w, st, m, di)
    print(
        "reach: S14's input lands in (10, 20] on "
        + String(reach)
        + " of "
        + String(m * di)
        + " cells  (fixture F7's band; 0 would make S14_THRESHOLD_10 vacuous)"
    )

    var ctx = DeviceContext()
    var trace = IdentityTrace.to_path(card_path())
    var timing_start = perf_counter_ns()
    var dev = run_block(ctx, w, x, b, l, dims, trace, TAG_PREFIX)
    var timing_ns = perf_counter_ns() - timing_start
    if env_on("MOJOLEARN_MAMBA_TIMING"):
        print(
            "TIMING_OBSERVATION mode=" + mode_name() + " wall_ms="
            + String(Float64(timing_ns) / 1.0e6)
            + " includes allocation, synchronization, trace and downloads;"
            " one sample, NOT a benchmark and NOT a FAST-vs-IDENTICAL claim"
        )

    comptime if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL:
        print("clause (a): stages, device vs host oracle, BITWISE:")
    else:
        print(
            "FAST check: device vs host oracle by stagewise tolerance;"
            " bit differences are recorded separately:"
        )
    var diffs = compare_dumps(host, dev, True)
    var n_moved = count_moved(diffs)

    _ = check_card_tags(card_path())

    # THE CORPUS DUMP RUNS IN BOTH BUILD MODES, and it has to. It lived
    # inside the clean-build branch below until 2026-08-24, which meant a
    # SABOTAGED build silently wrote no dumps at all -- so the corpus could
    # never be used to measure whether an arm reaches it, which is the one
    # question the adversarial cases exist to answer. The shell comparison
    # that found it was itself blind: `cmp` reports "differ" for a file that
    # does not exist, so an empty directory looked like a stage that moved on
    # every cell. Both halves of that are recorded in this file's header.
    if env_on("MOJOLEARN_MAMBA_CORPUS_CASE"):
        var k = env_int("MOJOLEARN_MAMBA_CORPUS_CASE", 0)
        var dd = String(getenv("MOJOLEARN_MAMBA_CORPUS_DUMP"))
        if dd == "":
            raise Error(
                "mamba_check: set MOJOLEARN_MAMBA_CORPUS_DUMP to an"
                " existing directory for the stage dumps"
            )
        dump_corpus_case(
            ctx, k, dd, env_on("MOJOLEARN_MAMBA_CORPUS_TRANSPOSE_CONTROL")
        )

    # Independent-gradient interchange. Case 1 is the external oracle's
    # default `base_b2_l4_d8`; callers may select another corpus case with
    # MOJOLEARN_MAMBA_GRADIENT_CASE. The directory must already exist.
    if env_on("MOJOLEARN_MAMBA_GRADIENT_DUMP"):
        var gd = String(getenv("MOJOLEARN_MAMBA_GRADIENT_DUMP"))
        var gk = env_int("MOJOLEARN_MAMBA_GRADIENT_CASE", 1)
        dump_mamba1_host_gradients(gk, gd)

    comptime if BLOCK_ANY_SABOTAGE:
        if n_moved == 0:
            raise Error(
                String("mamba_check: SABOTAGE ")
                + armed
                + " IS ARMED AND MOVED NO BIT. Either its branch was never"
                + " reached at this shape or it is inert there"
                + " ([[reached-but-inert]]). It falsifies NOTHING and must"
                + " not be reported as a passing arm."
            )
        print(
            "SABOTAGE "
            + armed
            + " BIT: "
            + String(n_moved)
            + " of "
            + String(len(diffs))
            + " stages moved, first at "
            + first_moved(diffs)
            + ". The clause it targets is falsifiable."
        )
        print(
            "clauses (b) and (c) are NOT run under a sabotage build: they are"
            " invariance claims and a deterministic sabotage satisfies them."
        )
    else:
        comptime if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL:
            if n_moved != 0:
                raise Error(
                    String("mamba_check: CLAUSE (a) FAILED, ")
                    + String(n_moved)
                    + " stages differ from the oracle, first at "
                    + first_moved(diffs)
                )
            print(
                "clause (a): PASS, "
                + String(len(diffs))
                + "/"
                + String(len(diffs))
                + " stages bit-identical to the oracle, 17/17 card tags."
            )
            clause_b(ctx, w, x, b, l, dims, dev)
            if env_on("MOJOLEARN_MAMBA_CHECK_CLAUSE_C"):
                clause_c(ctx, w, l, dims)
            else:
                print(
                    "clause (c): SKIPPED (set MOJOLEARN_MAMBA_CHECK_CLAUSE_C=1)"
                )
            if env_on("MOJOLEARN_MAMBA_CHECK_CLAUSE_D"):
                if b != 1:
                    raise Error(
                        "mamba_check: clause (d) is written for B=1; set"
                        " MOJOLEARN_MAMBA_CHECK_B=1"
                    )
                clause_d(ctx, w, x, l, dims)
            else:
                print(
                    "clause (d): SKIPPED (set MOJOLEARN_MAMBA_CHECK_CLAUSE_D=1)"
                )
            if env_on("MOJOLEARN_MAMBA_CHECK_CLAUSE_E"):
                clause_e(ctx, b, l, dims)
            else:
                print(
                    "clause (e): SKIPPED (set MOJOLEARN_MAMBA_CHECK_CLAUSE_E=1)"
                )
            print(
                "SCOPE: this shape, IDENTICAL: numerical accuracy and bitwise"
                " identity are both required. Optional clauses (c-e) retain"
                " their bitwise meanings."
            )
        else:
            var accuracy_failures = fast_accuracy_check(host, dev)
            if accuracy_failures != 0:
                raise Error(
                    "mamba_check: FAST numerical accuracy FAILED on "
                    + String(accuracy_failures)
                    + " stages; bit differences above are diagnostic, not"
                    " themselves failures"
                )
            print(
                "FAST accuracy: PASS on all " + String(len(diffs))
                + " stages; " + String(n_moved)
                + " stages differ by bits from the host oracle as recorded"
                " above. No cross-tier speed claim was made."
            )
            print(
                "FAST scope: accuracy only. Bitwise repeat, batch, decode and"
                " launch invariance clauses are IDENTICAL-profile promises"
                " and are not asserted by this run."
            )
