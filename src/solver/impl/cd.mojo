# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""`cuml/cpp/src/solver/cd.cuh` -- `cdFit` and `cdPredict`, coordinate descent
for Lasso / ElasticNet (cuML 26.08.00).

The control plane below is `cdFit` line for line
(`cd.cuh:115-274`); every RAFT primitive it calls is under
`solver/impl/{linalg,stats,glm,functions}/` with its own header, and the
only thing cuML never needed -- a reduction whose shape is the same on
three vendors -- is `solver/checks/profile_dot.mojo`.

THE OBJECTIVE, AND THE DOCSTRING THAT UNDERSTATES IT. `cd.cuh:77-84`
documents

    f(coef) = 1/2 ||labels - input coef||^2
            + 1/2 alpha (1 - l1_ratio) ||coef||^2 + alpha l1_ratio ||coef||_1

but the CODE (`cd.cuh:168-169`) scales both penalties by `n_rows`:

    l2_alpha = (1 - l1_ratio) * alpha * n_rows
    l1_alpha =      l1_ratio  * alpha * n_rows

so what is minimized is `n_rows` times scikit-learn's ElasticNet objective

    (1/(2n)) ||y - Xw||^2 + alpha l1_ratio ||w||_1 + (alpha/2)(1 - l1_ratio) ||w||^2

and the two libraries agree on `alpha` and `l1_ratio` exactly (scikit-learn
`_cd_fast.pyx` uses the same `l1_reg = alpha l1_ratio n`, `l2_reg = alpha
(1 - l1_ratio) n` in its coordinate update). Their docstring is off by the
factor `n`; the code is what is implemented. The STOPPING RULE is
scikit-learn's, not cuML's (lane w520-s1a: `cd_sweep_candidate`,
`cd_gap_rows`, `cd_gap_gram` below): the coefficient test below only names a
candidate sweep, at which the duality gap decides; `tol` defaults to 1e-4 as
scikit-learn's. The soft-threshold guard is cuML's.

THE PER-COORDINATE STEP (`cd.cuh:189-229`), five device operations and NO
host read:

    conv.coef = coef[ci]                                       raft::copy
    residual += coef[ci] * X[:, ci]                            axpy, DEVICE alpha
    coef[ci]  = dot(X[:, ci], residual)                        gemv (cuBLAS)
    cdUpdateCoefKernel<<<1, 1>>>(coef + ci, squared + ci, conv, l1_alpha)
    residual += conv.coef * X[:, ci]      (conv.coef == -new)  axpy, DEVICE alpha

The first axpy ADDS the old coefficient's contribution back into the
residual (so the dot sees the residual WITHOUT coordinate `ci`) and the
second removes the new one; `cdUpdateCoefKernel` stores `-r` into
`conv.coef` precisely so the second axpy can read its alpha from device
memory. The host reads `ConvState` ONCE per epoch (`cd.cuh:231-232`) and
stops on

    coefMax < tol  ||  diffMax / coefMax < tol                 cd.cuh:236

`cdUpdateCoefKernel` (`cd.cuh:51-68`):

    coef = *coefLoc
    r = coef > l1_alpha ? coef - l1_alpha : (coef < -l1_alpha ? coef + l1_alpha : 0)
    squared = *squaredLoc
    r = squared > 1e-5 ? r / squared : 0
    diff = |convState.coef - r|;  diffMax = max(diffMax, diff)
    absv = |r|;                   coefMax = max(coefMax, absv)
    convState.coef = -r;  *coefLoc = r

`squared` is the column's sum of squares PLUS `l2_alpha` (`cd.cuh:173`,
`addScalar`), and the `1e-5` guard is ABSOLUTE on a quantity that scales
with `n_rows` and with the square of the data -- the `OLS_NONZERO_THRESH`
class `glm/README.md` records for `lstsqEig`. Carried as theirs, named in
`solver/NOT_IMPLEMENTED.tsv`, and the card records `cd.squared` so a column the
guard zeroes is visible.

WHAT IS REFUSED BY NAME (every one raises with the parameter's name):
`loss != SQRD_LOSS` (`cd.cuh:130`, theirs asserts too), `sample_weight`
(`cd.cuh:136-163,:240-251`, the weighted arms; `cd_fit_weighted` serves
them on the transformed problem), `n_cols
<= 0`, `n_rows <= 1` (theirs, `cd.cuh:128-129`), `alpha < 0` and `l1_ratio`
outside `[0, 1]` (cuML's Python layer, `elastic_net.py:199-206`), and --
DEVIATION 613, ours -- a non-finite `alpha`, a NaN `l1_ratio`, a NaN `tol`
(their guards let every NaN through).

`shuffle = true` (scikit-learn's selection='random') is SERVED since lane w689 (it was refused: cuML's `std::shuffle`
is not specified by the standard, so its permutation is not a pure function of the seed). The order is not cuML's
and not scikit-learn's bits: scikit-learn's law (each visit a uniform draw with replacement) from Mojolearn's own
counter-based stream, `solver/impl/cd_selection.mojo` (see `cd_fit_traced`).

THE CARD AND NaN (DEVIATION 612, `solver/checks/record_canon.mojo`):
every float stage is hashed through a copy whose NaNs are rewritten to the
one payload `0x7FC00000`, because a computed NaN's payload is the vendor's
(IDENTITY_PATHS row 39) and a non-finite label or an overflowing dot can
put one in `residual`, `coef` and `ConvState` (the soft threshold maps a
NaN dot to a `0` coefficient; cuML does the same and never says which NaN).

IDENTITY (DEVIATION 610). cuML's `cdFit` runs its four row-length
reductions on three fold shapes (the colNorm and the means on a RAFT
kernel chosen by SM count, the dot on cuBLAS), and the per-coordinate
branch `coef > l1_alpha` and the per-epoch stopping test both branch on
those bits, so the ITERATION COUNT is a function of the card. Under
IDENTICAL every one of them is the `gemm.fp32.v1` dot (`profile_dot.mojo`),
the two axpys are `identical_mul_add` with `ftz` on the residual, and the
update kernel flushes its quotient, its `diff` and its `|r|` -- so `coef`,
`residual`, `ConvState`, the epoch count and the intercept are a function of
the inputs alone, and the card (`cd_fit_traced`) carries each of them per
epoch: `cd.input.x/y`, `cd.l1_alpha/l2_alpha`, `cd.mu_input/mu_labels`,
`cd.colnorm`, `cd.squared`, `cd.sweepNNN.coef/resid/conv`, `cd.final.coef`,
`cd.intercept`, `cd.n_iter`.

`CdLaunch` is the SCHEDULING surface the gates turn: the axpy block size
and grid shape and the gemm lane's execution plan for the dot. None of them
can reach a bit, and `check_cd_is_launch_invariant` is what keeps that
sentence true.
"""

from core.device_plan import DevicePlan, device_plan_current
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from std.memory import bitcast, stack_allocation
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from std.sys.compile import is_defined

from gemm.gemm import gemv_n, gemm_nt, fast_gram_output_rows
from checks.numerics import NUMERIC_FAST
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from core.identity_trace import IdentityTrace
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL, ftz
from solver.checks.profile_dot import (
    profile_dot_into,
    profile_dot_workspace_floats,
)
from solver.checks.record_canon import (
    record_device_canon,
    record_scalar_f32_canon,
)
from solver.multi_gpu import DotShard
from solver.impl.functions.linear_reg import linear_reg_h
from glm.impl.preprocess import post_process_data, pre_process_data
from solver.impl.linalg.axpy import AXPY_TPB, axpy_device_alpha
from std.os import getenv
from checks.numerics import identical_mul_add
from checks.numerics import identical_mul64  # lane w520-s1a: the duality gap's pinned float64 products
from checks.numerics import identical_div  # lane w520-s1a: the candidate test's quotient (cd_sweep_candidate)
from gemm.checks.gemm_identical import (
    APPLE_LEAF_PREFETCH,
    CONTRACT_MAX_LEAVES,
    PLAN_SPLITK,
    SPLITK_FOLD_TPB,
    SPLITK_LEAF_LAUNCH_TPB,
    choose_gemm_plan,
    contract_partition,
    identical_gemm_leaf_kernel,
)
from solver.impl.linalg.norm import col_norm_l2_squared
from gemm.checks.gemm_identical import identical_gemm_into, identical_gemm_workspace_max_floats
from gemm.contract import OP_NT
from solver.impl.cd_gram_rule import CD_IDN_GRAM_ON, CD_PRECOMPUTE_AUTO, CD_PRECOMPUTE_FALSE, cd_idn_gram_shape
from solver.impl.cd_gram_rule import (  # lane w732: a given Gram matrix
    CD_PRECOMPUTE_GIVEN, cd_gram_element_col, cd_gram_element_row, cd_gram_means_are_zero, cd_gram_refusal,
)
# TOMBSTONE: MOJOLEARN_IDN_CD_GRAM_EPOCHS_64 (DROPPED-slower) deleted 2026-10-10 by lane/postmerge-act-6; code recoverable at 9f83ea479.
# Tried: the C2 imports (CD_EK_SMALL_COLS, IDN_CD_GRAM_EPOCHS_64).
# Restore: git apply experiments/removed/MOJOLEARN_IDN_CD_GRAM_EPOCHS_64.patch; record in docs/TOMBSTONES.md.
from checks.rtf_seam import rtf_mul_add
from checks.kernel_matrix import TARGET_COLUMN, COLUMN_NVIDIA, COLUMN_AMD
from solver.impl.shuffle import init_shuffle
from solver.impl.cd_selection import cd_fill_random_order, cd_random_coordinate, cd_seed_word  # lane w689
from solver.impl.solvers.params import LOSS_SQRD_LOSS, loss_funct_name

#: SABOTAGE (a no-op in every build that does not name it): the soft
#: threshold's subtraction is spelled with its operands swapped and negated,
#: `-(l1_alpha - coef)` for `coef - l1_alpha` and `l1_alpha + coef` for
#: `coef + l1_alpha`. IEEE subtraction is exactly anticommutative and
#: addition exactly commutative in round-to-nearest, so this MUST move no
#: bit; `check_cd_soft_threshold_operand_order` builds with it and REPORTS.
comptime SAB_SOFT_SWAP = is_defined["MOJOLEARN_CD_SABOTAGE_SOFT_SWAP"]()

#: SABOTAGES for IDENTITY_PATHS row 39 (each a no-op unless named): the
#: `coefMax` fold is respelled as a HARDWARE `max` whose candidate is the
#: SIGNED `r` when `r` is a zero (so a -0.0 becomes a candidate, which the
#: `abs()` spelling never lets happen) and `|r|` otherwise -- bit-inert on
#: every fixture without a zero coefficient. `max(conv, cand)` (ZERO_FOLD
#: _MAX) returns the SECOND operand on Apple, so a trailing -0.0 coordinate
#: leaves -0.0 in `ConvState.coefMax`; NVIDIA/AMD's IEEE-2019 maximum
#: returns +0.0 and cannot see it. The swapped `max(cand, conv)` (ZERO_FOLD
#: _MAX_SWAPPED) returns the +0.0 seed on Apple and +0.0 on the others: a
#: spelling that is inert everywhere by accident of operand order. The
#: `check_cd_signed_zero_coefficients` gate runs both; the README has the
#: lines.
comptime SAB_ZERO_FOLD_MAX = is_defined["MOJOLEARN_CD_SABOTAGE_ZERO_FOLD_MAX"]()
comptime SAB_ZERO_FOLD_MAX_SWAPPED = is_defined[
    "MOJOLEARN_CD_SABOTAGE_ZERO_FOLD_MAX_SWAPPED"
]()

#: `cd.cuh:62`'s guard, `math_t(1e-5)`.
comptime CD_SQUARED_GUARD = Float32(1.0e-5)

#: FAST on Apple: coordinate descent in GRAM form when the data is tall
#: (n_rows >= 4 * n_cols, n_cols <= CD_GRAM_MAX_COLS, see below). One product
#: [X ; y] [X ; y]^T gives G = X^T X and c = X^T y; every sweep then runs on
#: the host in float64 over p-sized vectors -- rho = c_j + G_jj w_j, the
#: same soft-threshold / (G_jj + l2) update and guard, c -= G[:, j] dw --
#: instead of two axpys and a dot over all n_rows per coordinate. The same
#: cyclic algorithm and convergence test on the same objective; only the
#: rounding differs.
# TOMBSTONE: MOJOLEARN_CD_FAST_GRAM_OFF (old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-20-linear; code recoverable at d75e2fbb7a.
# Restore: git apply experiments/removed/MOJOLEARN_CD_FAST_GRAM_OFF.patch; record in docs/TOMBSTONES.md.
comptime CD_FAST_GRAM = (
    GLOBAL_NUMERIC_MODE == NUMERIC_FAST
    and TARGET_HAS_APPLE_GPU
)
#: Widest design the Gram path takes. Was 256 (just above istella's 220
#: features); removed as benchmark-tuned on 2026-10-04, replacement
#: UNMEASURED. The limit now comes from the grid kernel's scratch: the
#: per-chunk tile partials are nch * npairs * CD_GG_TS^2 floats, about
#: n p^2 / (2 CD_GG_CH), which stays no larger than X itself (n p floats)
#: while p <= 2 CD_GG_CH = 16384. The host Gram (p^2 float64) is at most a
#: quarter of X's bytes under the tall rule n >= 4 p, and the per-epoch host
#: sweep (p^2) at most a quarter of one row sweep (n p). `-D
#: MOJOLEARN_LEGACY_NARROW_CD_GRAM` restores the old 256 cap.
comptime CD_GRAM_MAX_COLS = 256 if is_defined[
    "MOJOLEARN_LEGACY_NARROW_CD_GRAM"
]() else 2 * 8192
# TOMBSTONE: MOJOLEARN_CD_FAST_GRID_GRAM_OFF (old path, superseded by the measured FAST+Apple default) deleted 2026-11-15 by lane/expdel-03-linear (cd_gram_partial_kernel, CD_GRAM_ROWS and the staged [X ; y] copy + gemm_nt Gram arm of cd_fit_traced); code recoverable at e592fb6e9f.
# Restore: git apply experiments/removed/MOJOLEARN_CD_FAST_GRID_GRAM_OFF.patch; record in docs/TOMBSTONES.md.


# TOMBSTONE: MOJOLEARN_CD_GRAM_BLOCKS (opt-in arm, no A/B recorded) deleted 2026-11-15 by lane/expdel2-20-linear (cd_gram_blocks_kernel, CD_GB_ROWS, CD_GB_TPB, CD_GRAM_CELLS and its branch in cd_fit_traced); code recoverable at 6e1b6c3514.
# Restore: git apply experiments/removed/MOJOLEARN_CD_GRAM_BLOCKS.patch; record in docs/TOMBSTONES.md.
# DELETED AGAIN 2026-12-03 by lane/purge-classical (MOJOLEARN_CD_GRAM_BLOCKS: restored 2026-11-15, never measured; `fast` is active): code recoverable at c5085ac112; Restore: git apply ~/mojolearn-evidence/experiments-removed/<DEFINE>.purge-classical.patch



# ===========================================================================
# lane/apple-fast-linear (2026-10-02): THE CD_FAST_GRAM PRODUCT ON THE GRID
# ===========================================================================
#
# Two build defines, FAST + Apple only (inside CD_FAST_GRAM), default on:
#
#   -D MOJOLEARN_CD_FAST_GRID_GRAM=1   [X ; y]^T [X ; y] as 32 x 32 tiles over
#       8192-row chunks (both operands staged in threadgroup memory, 4 cells
#       a thread, x_linear/enetcv_fast.mojo ef_gram_kernel's shape), the
#       chunks folded on the device (`cd_grid_gram_red_kernel`), ONE readback
#       of (p + 1)^2 floats. Cause (cd_fit_traced below, the `bmat` arm): the
#       FAST Gram first copies X and y into a (p + 1) x n buffer (884 MB on
#       Istella) and then runs `gemm_nt` -- MAX's matmul at M = N = 221,
#       K = 1,000,000, which has no split-K on Apple, so 16 output tiles'
#       worth of threadgroups carry a million-deep reduction -- or, at
#       p < 32, `cd_gram_partial_kernel`'s 1024-thread blocks over 256 rows.
#       Expected: the Gram at memory speed and no copy of X.
#
#   -D MOJOLEARN_CD_FAST_ROWMAJOR=1    (with solver/estimator.mojo)
#       X arrives ROW-MAJOR as the caller holds it (main's `cd_fit_host`
#       takes a C-order design and transposes it on the device,
#       lane/gap-nv-classical2; here that transpose is skipped and the grid
#       Gram reads row-major tiles), no centering and
#       un-centering passes over X (`pre_process_data` / `post_process_data`,
#       two read-write passes, the second only to restore a copy nobody
#       reads), no `colNorm` pass. The column means come from the same
#       chunks (`cd_grid_sums_kernel`), the Gram is centered at them while
#       the tiles are staged, and the intercept is `y_mean - mu . w` on the
#       host from the means read back beside the Gram. The sweeps are the
#       Gram sweeps already here (the same words). Refused by name where
#       CD_FAST_GRAM does not hold (IDENTICAL builds compile the old code).
#
# Default on (FAST + Apple) since the M3 A/B (istella n=1: lasso 264 -> 149
# ms with both, enet 262 -> 143 ms, r2 .2616 -> .2609). The grid Gram is the
# only Gram of the CD_FAST_GRAM path (its `_OFF` rollback to the staged copy
# + `gemm_nt` / `cd_gram_partial_kernel` was deleted 2026-11-15), and the
# row-major arm takes every shape the grid Gram serves (its `_OFF` rollback
# was deleted 2026-11-15 too). The old `-D MOJOLEARN_CD_FAST_GRID_GRAM` /
# `_ROWMAJOR` names are harmless.
comptime CD_FAST_GRID_GRAM = CD_FAST_GRAM
# TOMBSTONE: MOJOLEARN_CD_FAST_ROWMAJOR_OFF (old path, superseded by the measured FAST+Apple default) deleted 2026-11-15 by lane/expdel-03-linear; code recoverable at 7d40f892a7.
# Restore: git apply experiments/removed/MOJOLEARN_CD_FAST_ROWMAJOR_OFF.patch; record in docs/TOMBSTONES.md.
comptime CD_FAST_ROWMAJOR = CD_FAST_GRID_GRAM


def cd_fast_rowmajor_serves(n_rows: Int, n_cols: Int) -> Bool:
    """CD_FAST_ROWMAJOR: whether `cd_fit_traced` takes this shape row-major
    (its guard below); False in every other build."""
    comptime if CD_FAST_ROWMAJOR:
        return n_cols <= CD_GRAM_MAX_COLS and n_rows >= 4 * n_cols
    return False


# (The grid kernels of the Gram path, `cd_grid_sums_kernel`, `cd_grid_means_kernel`, `cd_grid_gram_kernel` and
# `cd_grid_gram_red_kernel`, with their cell helpers and the CD_GG_* sizes, are in the fast-only
# solver/impl/cd_fast.mojo: `cd_fit_traced` imports them inside its `comptime if CD_FAST_GRAM` branch.)


# ===========================================================================
# lane/linear-apple2: THE IDENTICAL SWEEP IN THREE LAUNCHES PER COORDINATE
# ===========================================================================
#
# Apple only (APPLE_LEAF_PREFETCH, IDENTICAL). A coordinate of the device
# sweep was six launches: remember, axpy, the profile dot's PLAN_SPLITK leaf
# and fold, update, axpy. They regroup into three, with every stored word
# computed by the same expression from the same words:
#
#   cd_axpy_pair_kernel   one thread per residual row: the PREVIOUS
#                         coordinate's closing axpy (alpha conv[0]) and this
#                         coordinate's opening axpy (alpha coef[ci]), each
#                         `axpy_device_alpha_kernel`'s
#                         `ftz(identical_mul_add(ftz(a), ftz(x), ftz(y)))`,
#                         in that order, one store;
#   identical_gemm_leaf_kernel   the profile dot's leaves, unchanged
#                         (the same launch `identical_gemm_with_plan` makes);
#   cd_fold_update_kernel one block: thread 0 remembers coef[ci] into
#                         conv[0] (after the pair kernel read the previous
#                         delta there), the block folds the P partials with
#                         `identical_gemm_fold_kernel`'s tree (cell 0,
#                         stride P) into coef[ci], and thread 0 runs
#                         `cd_update_coef`.
#
# Round 1's two-launch form (06ef7f558, reverted) put the axpys inside the
# leaf chains and lengthened them; here the axpys stay a coalesced
# elementwise pass. The last coordinate's closing axpy stays its own launch.

# TOMBSTONE: MOJOLEARN_CD_THREE_LAUNCH_OFF (old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-20-linear; code recoverable at b7039f2e07.
# Restore: git apply experiments/removed/MOJOLEARN_CD_THREE_LAUNCH_OFF.patch; record in docs/TOMBSTONES.md.
comptime CD_THREE_LAUNCH = (
    APPLE_LEAF_PREFETCH
    and GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
)


def cd_axpy_pair_kernel(
    residual: MutPointer[Float32, MutAnyOrigin],
    x: MutPointer[Float32, MutAnyOrigin],
    coef: MutPointer[Float32, MutAnyOrigin],
    conv: MutPointer[Float32, MutAnyOrigin],
    ci_in: Int32,
    prev_ci_in: Int32,
    n_in: Int32,
):
    var n = Int(n_in)
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= n:
        return
    var prev = Int(prev_ci_in)
    var r = residual.unsafe_load(i)
    if prev >= 0:
        var a0 = ftz(conv.unsafe_load(0))
        r = ftz(identical_mul_add(a0, ftz(x.unsafe_load(prev * n + i)), ftz(r)))
    var a1 = ftz(coef.unsafe_load(Int(ci_in)))
    r = ftz(identical_mul_add(a1, ftz(x.unsafe_load(Int(ci_in) * n + i)), ftz(r)))
    residual.unsafe_store(i, r)


comptime CD_STEP_TPB = 256
comptime CD_STEP_MAX_BLOCKS = 64
# TOMBSTONE: MOJOLEARN_CD_TWO_STEP_OFF (old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-20-linear; code recoverable at f2dad24e5a.
# Restore: git apply experiments/removed/MOJOLEARN_CD_TWO_STEP_OFF.patch; record in docs/TOMBSTONES.md.
comptime CD_TWO_STEP = (
    CD_THREE_LAUNCH
    and not SAB_SOFT_SWAP
    and not SAB_ZERO_FOLD_MAX
    and not SAB_ZERO_FOLD_MAX_SWAPPED
)
"""lane/linear-apple2: TWO launches per coordinate (Apple, IDENTICAL, on by
default). The fold and the
update of coordinate `prev` move into the NEXT coordinate's axpy launch,
`cd_step_kernel`: every block folds the P partials itself (the same tree)
and runs the update body on its own copy, so every block holds the same -r
for the closing axpy without waiting for another; block 0 alone stores it.
Two buffers keep every read race-free: the coefficients read this epoch
(coef_in) are not the ones written (coef_out), and the running maxima
alternate between two conv buffers per update. The epoch ends with a step
that only updates the last coordinate and applies its closing axpy."""


# ===========================================================================
# positive=True (lane w643, 2026-12-23; scikit-learn 1.9.1 `_cd_fast.pyx`
# `enet_coordinate_descent`: `if positive and tmp < 0: w[j] = 0.0`)
# ===========================================================================
# Every soft-threshold of this file is `c > l1 ? c - l1 : (c < floor ? c + l1 : 0)` with `floor` a kernel argument
# (`l1_floor`), computed once per fit by `cd_l1_floor`: -l1_alpha for the default fit (the very word the old
# `c < -l1_alpha` compared with: an exact negation, so no bit of a default fit moves) and CD_POSITIVE_FLOOR under
# positive=True, below every finite dot, so the negative branch is never taken and a dot below l1 (negative ones
# included) gives 0, scikit-learn's positive update. No branch, load or call is added inside any loop: the compare
# reads another register. The duality gap's dual norm under positive is the signed largest XtA word
# (`cd_gap_value`'s `positive`). Bits change only for a fit that sets positive=True.
comptime CD_POSITIVE_FLOOR = Float32(-3.4028234663852886e38)


@always_inline
def cd_l1_floor(l1_alpha: Float32, positive: Bool) -> Float32:
    """The negative branch's threshold of the soft-threshold: -l1_alpha, or CD_POSITIVE_FLOOR under positive=True."""
    return CD_POSITIVE_FLOOR if positive else -l1_alpha


def cd_step_kernel(
    residual: MutPointer[Float32, MutAnyOrigin],
    x: MutPointer[Float32, MutAnyOrigin],
    ws: MutPointer[Float32, MutAnyOrigin],
    coef_in: MutPointer[Float32, MutAnyOrigin],
    coef_out: MutPointer[Float32, MutAnyOrigin],
    squared: MutPointer[Float32, MutAnyOrigin],
    conv_in: MutPointer[Float32, MutAnyOrigin],
    conv_out: MutPointer[Float32, MutAnyOrigin],
    prev_in: Int32,
    ci_in: Int32,
    n_in: Int32,
    p_in: Int32,
    l1_alpha: Float32,
    l1_floor: Float32,
    stop: MutPointer[Float32, MutAnyOrigin],
):
    # lane n2-cd-qn-glm-loops: a sweep queued after the device decided the
    # stop (`cd_sweep_end_kernel`, stop[0] != 0) does nothing; every thread
    # reads the same word before the first barrier
    # lane w643 (positive): `l1_floor` is the negative branch's threshold, -l1_alpha (the same word the old
    # `c < -l1_alpha` compared with) or CD_POSITIVE_FLOOR under positive=True (`cd_l1_floor`), read once per launch
    if stop.unsafe_load(0) != Float32(0.0):
        return
    var tid = Int(thread_idx.x)
    var nth = Int(block_dim.x)
    var bid = Int(block_idx.x)
    var n = Int(n_in)
    var prev = Int(prev_in)
    var ci = Int(ci_in)
    var p_count = Int(p_in)
    var buf = stack_allocation[
        2 * CONTRACT_MAX_LEAVES + 1,
        Scalar[DType.float32],
        address_space = AddressSpace.SHARED,
    ]()
    var a0 = Float32(0.0)
    if prev >= 0:
        # identical_gemm_fold_kernel's tree for cell 0, stride P
        var cur = 0
        var nxt = CONTRACT_MAX_LEAVES
        var q0 = tid
        while q0 < p_count:
            buf[unsafe_offset = cur + q0] = ws.unsafe_load(q0)
            q0 += nth
        barrier()
        var w = p_count
        while w > 1:
            var pairs = w // 2
            var q = tid
            while q < pairs:
                buf[unsafe_offset = nxt + q] = ftz(
                    ftz(buf[unsafe_offset = cur + 2 * q])
                    + ftz(buf[unsafe_offset = cur + 2 * q + 1])
                )
                q += nth
            var w_next = pairs
            if w % 2 == 1:
                if tid == 0:
                    buf[unsafe_offset = nxt + pairs] = buf[unsafe_offset = cur + w - 1]
                w_next = pairs + 1
            barrier()
            var swap = cur
            cur = nxt
            nxt = swap
            w = w_next
        if tid == 0:
            var root = Float32(0.0)
            if p_count > 0:
                root = buf[unsafe_offset=cur]
            # cd_update_coef's body on the stored dot ftz(root), the
            # remembered coefficient coef_in[prev] and the maxima in conv_in
            var c = ftz(ftz(root))
            var r: Float32
            if c > l1_alpha:
                r = c - l1_alpha
            elif c < l1_floor:
                r = c + l1_alpha
            else:
                r = Float32(0.0)
            var sq = ftz(squared.unsafe_load(prev))
            if sq > CD_SQUARED_GUARD:
                r = r / sq
            else:
                r = Float32(0.0)
            r = ftz(r)
            var diff = ftz(abs(ftz(coef_in.unsafe_load(prev)) - r))
            var dmax = conv_in.unsafe_load(2)
            if dmax < diff:
                dmax = diff
            var absv = abs(r)
            var cmax = conv_in.unsafe_load(1)
            if cmax < absv:
                cmax = absv
            buf[unsafe_offset = 2 * CONTRACT_MAX_LEAVES] = -r
            if bid == 0:
                coef_out.unsafe_store(prev, r)
                conv_out.unsafe_store(0, -r)
                conv_out.unsafe_store(1, cmax)
                conv_out.unsafe_store(2, dmax)
        barrier()
        a0 = ftz(buf[unsafe_offset = 2 * CONTRACT_MAX_LEAVES])
    var a1 = Float32(0.0)
    if ci >= 0:
        a1 = ftz(coef_in.unsafe_load(ci))
    var i = bid * nth + tid
    var stride = Int(grid_dim.x) * nth
    while i < n:
        var r = residual.unsafe_load(i)
        if prev >= 0:
            r = ftz(identical_mul_add(a0, ftz(x.unsafe_load(prev * n + i)), ftz(r)))
        if ci >= 0:
            r = ftz(identical_mul_add(a1, ftz(x.unsafe_load(ci * n + i)), ftz(r)))
        residual.unsafe_store(i, r)
        i += stride


# ===========================================================================
# lane/gap-nv-classical2: ONE LAUNCH PER COORDINATE ON NVIDIA AND AMD
# ===========================================================================
#
# Off Apple the sweep ran six launches per coordinate (remember, axpy, the
# profile dot's split leaf and fold, update, axpy), two of them one thread,
# and read the 4 MB residual and the column three times. `cd_fused_step_kernel`
# is `cd_step_kernel` (the fold and update of `prev`, the closing axpy of
# `prev` and the opening axpy of `ci`) with the dot's LEAVES folded into the
# same pass: each block owns CD_FUSED_LEAVES consecutive leaves of the
# contract partition and walks them in windows of CD_FUSED_STEPS rows. The
# window's rows are updated coalesced (the same two
# `ftz(identical_mul_add(...))` per row, one store), the updated residual
# and the flushed column are staged in threadgroup memory, and thread `t`
# then runs leaf `t`'s chain over the window: `rtf_mul_add(ftz(x), ftz(r),
# acc)` in ascending row order, exactly `identical_gemm_leaf_kernel`'s chain
# on the same words. The leaf partials go to the other half of a two-buffer
# workspace, which the NEXT coordinate's launch folds with the same tree.
# Every stored word is the same expression of the same words, so no bit
# moves.
comptime CD_FUSED_LEAVES = 4
comptime CD_FUSED_STEPS = 128
comptime CD_FUSED_TPB = 128
comptime CD_FUSED_PER_THREAD = CD_FUSED_LEAVES * CD_FUSED_STEPS // CD_FUSED_TPB
# TOMBSTONE: MOJOLEARN_CD_FUSED_OFF (old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-20-linear; code recoverable at 1048118370.
# Restore: git apply experiments/removed/MOJOLEARN_CD_FUSED_OFF.patch; record in docs/TOMBSTONES.md.
comptime CD_FUSED = (
    GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
    and (TARGET_COLUMN == COLUMN_NVIDIA or TARGET_COLUMN == COLUMN_AMD)
    and not SAB_SOFT_SWAP
    and not SAB_ZERO_FOLD_MAX
    and not SAB_ZERO_FOLD_MAX_SWAPPED
)


def cd_fused_step_kernel(
    residual: MutPointer[Float32, MutAnyOrigin],
    x: MutPointer[Float32, MutAnyOrigin],
    ws_in: MutPointer[Float32, MutAnyOrigin],
    ws_out: MutPointer[Float32, MutAnyOrigin],
    coef_in: MutPointer[Float32, MutAnyOrigin],
    coef_out: MutPointer[Float32, MutAnyOrigin],
    squared: MutPointer[Float32, MutAnyOrigin],
    conv_in: MutPointer[Float32, MutAnyOrigin],
    conv_out: MutPointer[Float32, MutAnyOrigin],
    prev_in: Int32,
    ci_in: Int32,
    n_in: Int32,
    leaf_in: Int32,
    p_in: Int32,
    l1_alpha: Float32,
    l1_floor: Float32,
    stop: MutPointer[Float32, MutAnyOrigin],
):
    # lane n2-cd-qn-glm-loops: gated like `cd_step_kernel`; `l1_floor` as there (lane w643)
    if stop.unsafe_load(0) != Float32(0.0):
        return
    var tid = Int(thread_idx.x)
    var nth = Int(block_dim.x)
    var bid = Int(block_idx.x)
    var n = Int(n_in)
    var prev = Int(prev_in)
    var ci = Int(ci_in)
    var leaf = Int(leaf_in)
    var p_count = Int(p_in)
    var buf = stack_allocation[
        2 * CONTRACT_MAX_LEAVES + 1,
        Scalar[DType.float32],
        address_space = AddressSpace.SHARED,
    ]()
    var a0 = Float32(0.0)
    if prev >= 0:
        # cd_step_kernel's fold of `prev`'s P partials and its update body
        var cur = 0
        var nxt = CONTRACT_MAX_LEAVES
        var q0 = tid
        while q0 < p_count:
            buf[unsafe_offset = cur + q0] = ws_in.unsafe_load(q0)
            q0 += nth
        barrier()
        var w = p_count
        while w > 1:
            var pairs = w // 2
            var q = tid
            while q < pairs:
                buf[unsafe_offset = nxt + q] = ftz(
                    ftz(buf[unsafe_offset = cur + 2 * q])
                    + ftz(buf[unsafe_offset = cur + 2 * q + 1])
                )
                q += nth
            var w_next = pairs
            if w % 2 == 1:
                if tid == 0:
                    buf[unsafe_offset = nxt + pairs] = buf[unsafe_offset = cur + w - 1]
                w_next = pairs + 1
            barrier()
            var swap = cur
            cur = nxt
            nxt = swap
            w = w_next
        if tid == 0:
            var root = Float32(0.0)
            if p_count > 0:
                root = buf[unsafe_offset=cur]
            var c = ftz(ftz(root))
            var r: Float32
            if c > l1_alpha:
                r = c - l1_alpha
            elif c < l1_floor:
                r = c + l1_alpha
            else:
                r = Float32(0.0)
            var sq = ftz(squared.unsafe_load(prev))
            if sq > CD_SQUARED_GUARD:
                r = r / sq
            else:
                r = Float32(0.0)
            r = ftz(r)
            var diff = ftz(abs(ftz(coef_in.unsafe_load(prev)) - r))
            var dmax = conv_in.unsafe_load(2)
            if dmax < diff:
                dmax = diff
            var absv = abs(r)
            var cmax = conv_in.unsafe_load(1)
            if cmax < absv:
                cmax = absv
            buf[unsafe_offset = 2 * CONTRACT_MAX_LEAVES] = -r
            if bid == 0:
                coef_out.unsafe_store(prev, r)
                conv_out.unsafe_store(0, -r)
                conv_out.unsafe_store(1, cmax)
                conv_out.unsafe_store(2, dmax)
        barrier()
        a0 = ftz(buf[unsafe_offset = 2 * CONTRACT_MAX_LEAVES])
    if ci < 0:
        # the epoch's last step: `prev`'s closing axpy alone
        var i = bid * nth + tid
        var stride = Int(grid_dim.x) * nth
        while i < n:
            var r = residual.unsafe_load(i)
            r = ftz(identical_mul_add(a0, ftz(x.unsafe_load(prev * n + i)), ftz(r)))
            residual.unsafe_store(i, r)
            i += stride
        return
    var a1 = ftz(coef_in.unsafe_load(ci))
    comptime SP = CD_FUSED_STEPS + 1
    var xs = stack_allocation[
        CD_FUSED_LEAVES * SP, Scalar[DType.float32], address_space = AddressSpace.SHARED
    ]()
    var rs = stack_allocation[
        CD_FUSED_LEAVES * SP, Scalar[DType.float32], address_space = AddressSpace.SHARED
    ]()
    var g0 = bid * CD_FUSED_LEAVES
    var my_leaf = g0 + tid
    var mine = tid < CD_FUSED_LEAVES and my_leaf < p_count
    var my_begin = my_leaf * leaf
    var my_end = my_begin + leaf
    if my_end > n:
        my_end = n
    var acc = Float32(0.0)
    # the window's operands, loaded one window ahead of their use
    var rv = Array[Float32, CD_FUSED_PER_THREAD](fill=Float32(0.0))
    var pv = Array[Float32, CD_FUSED_PER_THREAD](fill=Float32(0.0))
    var cv = Array[Float32, CD_FUSED_PER_THREAD](fill=Float32(0.0))
    var w = 0
    comptime for u in range(CD_FUSED_PER_THREAD):
        var e = tid + u * CD_FUSED_TPB
        var lj = e // CD_FUSED_STEPS
        var s = e - lj * CD_FUSED_STEPS
        var lf = g0 + lj
        var i = lf * leaf + s
        if lf < p_count and s < leaf and i < n:
            rv[u] = residual.unsafe_load(i)
            if prev >= 0:
                pv[u] = x.unsafe_load(prev * n + i)
            cv[u] = x.unsafe_load(ci * n + i)
    while w < leaf:
        comptime for u in range(CD_FUSED_PER_THREAD):
            var e = tid + u * CD_FUSED_TPB
            var lj = e // CD_FUSED_STEPS
            var s = e - lj * CD_FUSED_STEPS
            var lf = g0 + lj
            var i = lf * leaf + w + s
            if lf < p_count and w + s < leaf and i < n:
                var r = rv[u]
                if prev >= 0:
                    r = ftz(identical_mul_add(a0, ftz(pv[u]), ftz(r)))
                var xv = ftz(cv[u])
                r = ftz(identical_mul_add(a1, xv, ftz(r)))
                residual.unsafe_store(i, r)
                xs[unsafe_offset = lj * SP + s] = xv
                rs[unsafe_offset = lj * SP + s] = r
        barrier()
        var wn = w + CD_FUSED_STEPS
        if wn < leaf:
            comptime for u in range(CD_FUSED_PER_THREAD):
                var e = tid + u * CD_FUSED_TPB
                var lj = e // CD_FUSED_STEPS
                var s = e - lj * CD_FUSED_STEPS
                var lf = g0 + lj
                var i = lf * leaf + wn + s
                if lf < p_count and wn + s < leaf and i < n:
                    rv[u] = residual.unsafe_load(i)
                    if prev >= 0:
                        pv[u] = x.unsafe_load(prev * n + i)
                    cv[u] = x.unsafe_load(ci * n + i)
        if mine:
            var s_end = my_end - (my_begin + w)
            if s_end > CD_FUSED_STEPS:
                s_end = CD_FUSED_STEPS
            var base = tid * SP
            for s in range(s_end):
                acc = rtf_mul_add(
                    ftz(xs[unsafe_offset = base + s]),
                    ftz(rs[unsafe_offset = base + s]),
                    acc,
                )
        barrier()
        w = wn
    if mine:
        ws_out.unsafe_store(my_leaf, ftz(acc))


def cd_fold_update_kernel(
    coef: MutPointer[Float32, MutAnyOrigin],
    ws: MutPointer[Float32, MutAnyOrigin],
    squared: MutPointer[Float32, MutAnyOrigin],
    conv: MutPointer[Float32, MutAnyOrigin],
    ci_in: Int32,
    p_in: Int32,
    l1_alpha: Float32,
    l1_floor: Float32,
):
    """Remember, `identical_gemm_fold_kernel`'s non-sabotage body for cell 0
    at stride P (P partials into threadgroup memory; level by level node q =
    ftz(ftz(child 2q) + ftz(child 2q + 1)); an odd tail carried bit for bit;
    the root stored ftz'd by thread 0), then thread 0 runs the update."""
    var ci = Int(ci_in)
    var p_count = Int(p_in)
    var tid = Int(thread_idx.x)
    var nth = Int(block_dim.x)
    if tid == 0:
        conv.unsafe_store(0, coef.unsafe_load(ci))
    var buf = stack_allocation[
        2 * CONTRACT_MAX_LEAVES,
        Scalar[DType.float32],
        address_space = AddressSpace.SHARED,
    ]()
    var cur = 0
    var nxt = CONTRACT_MAX_LEAVES
    var q0 = tid
    while q0 < p_count:
        buf[unsafe_offset = cur + q0] = ws.unsafe_load(q0)
        q0 += nth
    barrier()
    var w = p_count
    while w > 1:
        var pairs = w // 2
        var q = tid
        while q < pairs:
            buf[unsafe_offset = nxt + q] = ftz(
                ftz(buf[unsafe_offset = cur + 2 * q])
                + ftz(buf[unsafe_offset = cur + 2 * q + 1])
            )
            q += nth
        var w_next = pairs
        if w % 2 == 1:
            if tid == 0:
                buf[unsafe_offset = nxt + pairs] = buf[unsafe_offset = cur + w - 1]
            w_next = pairs + 1
        barrier()
        var swap = cur
        cur = nxt
        nxt = swap
        w = w_next
    if tid == 0:
        var root = Float32(0.0)
        if p_count > 0:
            root = buf[unsafe_offset=cur]
        coef.unsafe_store(ci, ftz(root))
        cd_update_coef(coef, ci_in, squared, conv, l1_alpha, l1_floor)


# ===========================================================================
# SCIKIT-LEARN'S STOPPING RULE (lane w520-s1a, 2026-12-21; replaces cuML's
# `coefMax < tol || diffMax / coefMax < tol`, cd.cuh:236)
# ===========================================================================
# sklearn/linear_model/_cd_fast.pyx `enet_coordinate_descent`: after a sweep,
# when the largest coefficient is zero, or the largest coefficient change is at
# most tol times the largest coefficient, or the sweep is the last, the duality
# gap is computed and the fit stops only when gap < tol * ||y||^2 (y centered).
# `cd_sweep_candidate` is the first test, one body for every kernel and the
# host loops; the gap is computed only at those candidate sweeps (the X^T r
# product is paid as often as scikit-learn pays it) by `cd_gap_rows` (the row
# sweeps: X^T r, r.r, r.y through the profile GEMM) or `cd_gap_gram` (the Gram
# sweeps, where q holds X^T r already), both folding the same words in
# float64 on the host in ascending order (`cd_gap_value`), so every column gets
# the same gap. The last gap computed is the fit's dual_gap_ (times n_rows).
# Bits change for every ElasticNet / Lasso fit on every column together.


@always_inline
def cd_sweep_candidate(cmax: Float32, dmax: Float32, tol: Float32) -> Bool:
    """scikit-learn's `w_max == 0.0 or d_w_max / w_max <= d_w_tol`: a quotient compared with tol, no product (nothing
    to contract), the quotient through `identical_div` as the identical host code spells it (lane w524)."""
    return cmax == Float32(0.0) or identical_div(dmax, cmax) <= tol


def cd_gap_value(
    xtr: List[Float64], w: List[Float64], rr: Float64, ry: Float64, l1: Float64, l2: Float64,
    positive: Bool = False,
) -> Float64:
    """scikit-learn's duality gap (`_cd_fast.pyx` `enet_coordinate_descent`, the
    dense branch) from X^T r, the coefficients, r.r and r.y, in float64, ascending:
    XtA = X^T r - l2 w, dual_norm = max |XtA| (with `positive`, max XtA: scikit-learn's
    `max(n_features, &XtA[0])` under positive=True); const = l1 / dual_norm when
    dual_norm > l1 (then gap = (r.r + const^2 r.r) / 2) else 1 (gap = r.r); then
    gap += l1 |w|_1 - const r.y + l2 (1 + const^2) |w|^2 / 2."""
    # every product is `identical_mul64` (the pinned, never-fused float64 product, IDENTITY_PATHS row 9) followed by a
    # plain add, in this fixed order (lane w520-s1a): the gap decides the stop, so x86-64 and Arm hosts and the GPU
    # columns' host tails get the same bits
    # lane w643: `positive` is decided once per call, outside the loop over the features: the default loop is the
    # old loop, statement for statement (dual starts at 0.0 there; scikit-learn's signed max over XtA starts at the
    # first word, so the positive loop starts below every finite word and a gap whose every XtA word is negative keeps
    # const = 1)
    var dual = 0.0
    var wl1 = 0.0
    var w2 = 0.0
    if positive:
        dual = -1.7976931348623157e308  # the most negative finite float64: any XtA word is above it
        for j in range(len(w)):
            var a = xtr[j] - identical_mul64(l2, w[j])
            if a > dual:
                dual = a
            wl1 = wl1 + abs(w[j])
            w2 = w2 + identical_mul64(w[j], w[j])
    else:
        for j in range(len(w)):
            var a = xtr[j] - identical_mul64(l2, w[j])
            if abs(a) > dual:
                dual = abs(a)
            wl1 = wl1 + abs(w[j])
            w2 = w2 + identical_mul64(w[j], w[j])
    var scale = 1.0  # scikit-learn's `const`
    var gap = rr
    var scale2 = 1.0
    if dual > l1:
        scale = l1 / dual
        scale2 = identical_mul64(scale, scale)
        gap = identical_mul64(0.5, rr + identical_mul64(rr, scale2))
    var t1 = identical_mul64(l1, wl1)
    var t2 = identical_mul64(scale, ry)
    var t3 = identical_mul64(identical_mul64(identical_mul64(0.5, l2), 1.0 + scale2), w2)
    gap = ((gap + t1) - t2) + t3
    return gap


def _cd_host_words(ctx: DeviceContext, mut buf: DeviceBuffer[DType.float32], count: Int) raises -> List[Float64]:
    """`count` device float32 words as host float64 values (one copy, synchronized)."""
    var h = ctx.enqueue_create_host_buffer[DType.float32](max(count, 1))
    ctx.enqueue_copy(dst_ptr=h.unsafe_ptr(), src_buf=buf.create_sub_buffer[DType.float32](0, max(count, 1)))
    ctx.synchronize()
    var out = List[Float64](capacity=count)
    for i in range(count):
        out.append(Float64(h.unsafe_ptr().unsafe_load(i)))
    _ = h^
    return out^


def cd_label_norm2(ctx: DeviceContext, mut labels: DeviceBuffer[DType.float32], n_rows: Int) raises -> Float64:
    """||y||^2 of the (centered) labels through the profile GEMM (one 1 x 1 x n cell, the oracle's `_col_dot`)."""
    var s = ctx.enqueue_create_buffer[DType.float32](1)
    var gws = ctx.enqueue_create_buffer[DType.float32](max(identical_gemm_workspace_max_floats(1, 1, n_rows), 1))
    var lb = labels.create_sub_buffer[DType.float32](0, n_rows)
    identical_gemm_into(ctx, s, labels, lb, gws, 1, 1, n_rows, OP_NT)
    var v = _cd_host_words(ctx, s, 1)
    _ = lb^
    _ = gws^
    _ = s^
    return v[0]


def cd_check_given_gram(
    ctx: DeviceContext, mut x: DeviceBuffer[DType.float32], n_rows: Int, n_cols: Int, given: List[Float32],
) raises:
    """(lane w732) scikit-learn's check of a given Gram matrix: its one element (`cd_gram_element_row` / `_col`) against
    the design's own, the dot of two columns through the profile GEMM (one 1 x 1 x n cell, the word X^T X would hold
    there), refused in scikit-learn's words. Once per fit given a Gram matrix."""
    var at_row = cd_gram_element_row(n_cols)
    var at_col = cd_gram_element_col(n_cols)
    var s = ctx.enqueue_create_buffer[DType.float32](1)
    var gws = ctx.enqueue_create_buffer[DType.float32](max(identical_gemm_workspace_max_floats(1, 1, n_rows), 1))
    var a = x.create_sub_buffer[DType.float32](at_row * n_rows, n_rows)
    var b = x.create_sub_buffer[DType.float32](at_col * n_rows, n_rows)
    identical_gemm_into(ctx, s, a, b, gws, 1, 1, n_rows, OP_NT)
    var computed = Float32(_cd_host_words(ctx, s, 1)[0])
    _ = a^
    _ = b^
    _ = gws^
    _ = s^
    var refusal = cd_gram_refusal(n_cols, computed, given)
    if refusal.byte_length() > 0:
        raise Error(refusal)


def cd_gap_rows(
    ctx: DeviceContext, mut x: DeviceBuffer[DType.float32], mut residual: DeviceBuffer[DType.float32],
    mut labels: DeviceBuffer[DType.float32], mut coef: DeviceBuffer[DType.float32], n_rows: Int, n_cols: Int,
    l1: Float32, l2: Float32, positive: Bool = False,
) raises -> Float64:
    """The row sweeps' duality gap at a candidate sweep: X^T r (n_cols cells), r.r and r.y through the profile GEMM
    (the column-major design is the rows of an n_cols x n_rows NT operand), then `cd_gap_value` on the host. Paid
    only at candidate sweeps (`cd_sweep_candidate`), as scikit-learn pays it."""
    var xtr = ctx.enqueue_create_buffer[DType.float32](n_cols)
    var rr = ctx.enqueue_create_buffer[DType.float32](1)
    var ry = ctx.enqueue_create_buffer[DType.float32](1)
    var wa = identical_gemm_workspace_max_floats(n_cols, 1, n_rows)
    var wb = identical_gemm_workspace_max_floats(1, 1, n_rows)
    var gws = ctx.enqueue_create_buffer[DType.float32](max(max(wa, wb), 1))
    identical_gemm_into(ctx, xtr, x, residual, gws, n_cols, 1, n_rows, OP_NT)
    var rb = residual.create_sub_buffer[DType.float32](0, n_rows)
    identical_gemm_into(ctx, rr, residual, rb, gws, 1, 1, n_rows, OP_NT)
    identical_gemm_into(ctx, ry, residual, labels, gws, 1, 1, n_rows, OP_NT)
    var vx = _cd_host_words(ctx, xtr, n_cols)
    var vr = _cd_host_words(ctx, rr, 1)
    var vy = _cd_host_words(ctx, ry, 1)
    var vw = _cd_host_words(ctx, coef, n_cols)
    _ = rb^
    _ = gws^
    _ = xtr^
    _ = rr^
    _ = ry^
    return cd_gap_value(vx, vw, vr[0], vy[0], Float64(l1), Float64(l2), positive)


def cd_warm_residual(
    ctx: DeviceContext, mut x: DeviceBuffer[DType.float32], n_rows: Int, n_cols: Int,
    mut coef: DeviceBuffer[DType.float32], mut residual: DeviceBuffer[DType.float32],
) raises:
    """warm_start's start state (lane w659; scikit-learn 1.9.1 `_cd_fast.pyx` enet_coordinate_descent:
    `R = y - np.dot(X, w)` from the initial w): `residual` holds the (centered) labels and becomes y - X coef, once
    per warm fit, before any sweep. X coef is the predict product (`linear_reg_h`, the GEMM `cd_predict` runs, so the
    host column's `gemm_oracle` OP_TN cell is the same word), then one `axpy_device_alpha` of -1 (each row
    `ftz(identical_mul_add(-1, ftz(xw), ftz(y)))`, the host column's statement too). `x` is the column-major design
    the sweeps read. Never called by a cold fit."""
    var xw = ctx.enqueue_create_buffer[DType.float32](n_rows)
    var minus_one = ctx.enqueue_create_buffer[DType.float32](1)
    ctx.enqueue_memset(minus_one, Float32(-1.0))
    linear_reg_h(ctx, x, n_rows, n_cols, coef, xw, Float32(0.0))
    axpy_device_alpha(ctx, residual, xw, 0, minus_one, 0, n_rows)
    ctx.synchronize()
    # [[mojo-buffer-freed-at-last-use]]: both scratch buffers outlive the queue
    _ = xw^
    _ = minus_one^


def cd_gap_gram(
    ctx: DeviceContext, mut q_now: DeviceBuffer[DType.float32], mut q0: DeviceBuffer[DType.float32],
    mut coef: DeviceBuffer[DType.float32], n_cols: Int, yy: Float64, l1: Float32, l2: Float32,
    positive: Bool = False,
) raises -> Float64:
    """The Gram sweeps' duality gap: `q_now` holds X^T r (q - G w, the sweep kernels' words), `q0` X^T y: with
    w.Gw = w.(q0 - q_now), r.r = ||y||^2 - w.q0 - w.q_now and r.y = ||y||^2 - w.q0 (float64, ascending; the q0 words
    flushed as the kernels read them), then `cd_gap_value`."""
    var vq = _cd_host_words(ctx, q_now, n_cols)
    var v0 = _cd_host_words(ctx, q0, n_cols)
    var vw = _cd_host_words(ctx, coef, n_cols)
    var wq = 0.0
    var wc = 0.0
    for j in range(n_cols):
        wq = wq + identical_mul64(vw[j], Float64(ftz(Float32(v0[j]))))  # pinned product, then the add (row 9)
        wc = wc + identical_mul64(vw[j], vq[j])
    return cd_gap_value(vq, vw, yy - wq - wc, yy - wq, Float64(l1), Float64(l2), positive)


def cd_sweep_end_kernel(
    conv: MutPointer[Float32, MutAnyOrigin],
    last: MutPointer[Float32, MutAnyOrigin],
    cst: MutPointer[Float32, MutAnyOrigin],
    tol: Float32,
):
    """The end of one row sweep of the two-step / fused coordinate (lane
    n2-cd-qn-glm-loops), one thread: the sweep's last maxima `last[0..2]`
    (-r, coef_max, diff_max) into `conv` (the words the host used to copy
    there), the sweep count `cst[1]` (UInt32 bits) + 1, the maxima into
    `cst[2..3]`, and the stopping test the host ran (`coef_max < tol or
    diff_max / coef_max < tol`, the same Float32 operands) into `cst[0]`.
    Once `cst[0]` is set it does nothing, and neither do the gated step
    kernels of the sweeps queued after it, so the host reads `cst` once per
    CD_ROW_POLL sweeps and the fit stops at the same sweep with the same
    words."""
    if cst.unsafe_load(0) != Float32(0.0):
        return
    var neg_r = last.unsafe_load(0)
    var cmax = last.unsafe_load(1)
    var dmax = last.unsafe_load(2)
    conv.unsafe_store(0, neg_r)
    conv.unsafe_store(1, cmax)
    conv.unsafe_store(2, dmax)
    cst.unsafe_store(
        1, bitcast[DType.float32](bitcast[DType.uint32](cst.unsafe_load(1)) + UInt32(1))
    )
    cst.unsafe_store(2, cmax)
    cst.unsafe_store(3, dmax)
    # a CANDIDATE stop (lane w520-s1a): the host computes the duality gap and clears cst[0] to go on
    if cd_sweep_candidate(cmax, dmax, tol):
        cst.unsafe_store(0, Float32(1.0))


# ===========================================================================
# lane/fam-linear (2026-10-04): IDENTICAL GRAM SWEEPS, EVERY VENDOR
# ===========================================================================
#
# The row sweeps read the residual and a column of X once per coordinate:
# n_cols launches over n_rows rows per epoch, and one host read per epoch.
# CD_IDN_GRAM forms the Gram once, G = X^T X and q = X^T y through the
# profile GEMM (`identical_gemm_into`, OP_NT over the column-major design:
# the same contract partition and fold tree on every vendor), and then runs
# the SAME cyclic algorithm on the n_cols x n_cols Gram, where q stays
# X^T residual:
#
#     old   = ftz(coef[j])
#     c     = ftz(fma(ftz(G[j, j]), old, q[j]))      x_j . (residual + old x_j)
#     r     = SoftThreshold(c, l1_alpha) / squared[j]   (`cd_update_coef`'s
#             statements, guard included), r = ftz(r)
#     delta = ftz(old - r)
#     q[k]  = ftz(fma(delta, ftz(G[k, j]), q[k]))    every k, one thread each
#
# with `cd_update_coef`'s strict-`<` maxima and the same stopping test
# (`coef_max < tol or diff_max / coef_max < tol`), decided ON THE DEVICE:
# one launch runs up to CD_IDN_GRAM_EPOCHS epochs and freezes at the epoch
# that converged; the host reads four words per launch. The sweep is one
# block because the algorithm is sequential in j; inside a coordinate every
# q[k] moves in parallel (thread k owns q[k] in a register, the shared page
# carries delta and the two maxima between barriers).
#
# BITS CHANGE (the rounding of each coordinate's dot differs from the row
# form) on NVIDIA, AMD, Apple and the host column together:
# `solver/host/cd_oracle.mojo::cd_oracle_fit(gram=True)` is the same
# arithmetic, and `solver/impl/cd_gram_rule.mojo` is the one shape rule both
# read. A traced fit (MOJOLEARN_IDENTITY_TRACE) and a fit that wants the
# residual keep the row sweeps on both columns, so the stage card and its
# checks are unchanged. MOJOLEARN_CD_IDN_GRAM_OFF is deleted (TOMBSTONE in
# solver/impl/cd_gram_rule.mojo).
comptime CD_IDN_GRAM = (
    GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
    and CD_IDN_GRAM_ON
    and not SAB_SOFT_SWAP
    and not SAB_ZERO_FOLD_MAX
    and not SAB_ZERO_FOLD_MAX_SWAPPED
)
comptime CD_IDN_GRAM_TPB = 256
comptime CD_IDN_GRAM_EPOCHS = 16
#: launches queued between host reads of the Gram state (lane
#: n2-cd-qn-glm-loops): at most CD_IDN_GRAM_POLL - 1 empty launches after
#: convergence, each returning at entry
comptime CD_IDN_GRAM_POLL = 4
#: row sweeps queued between host reads on the fused NVIDIA / AMD row path
#: (`cd_sweep_end_kernel` decides the stop on the device; the gated step
#: kernels of a sweep after it return at entry)
comptime CD_ROW_POLL = 8


def cd_idn_gram_sweep_kernel[RANDOM: Bool, WIDE: Bool = False](
    g: MutPointer[Float32, MutAnyOrigin],
    q: MutPointer[Float32, MutAnyOrigin],
    coef: MutPointer[Float32, MutAnyOrigin],
    squared: MutPointer[Float32, MutAnyOrigin],
    state: MutPointer[Float32, MutAnyOrigin],
    p_in: Int32,
    epochs_in: Int32,
    l1_alpha: Float32,
    l1_floor: Float32,
    tol: Float32,
    seed_in: Int32,
):
    """Up to `epochs_in` Gram sweeps in one block of CD_IDN_GRAM_TPB threads
    (n_cols <= CD_IDN_GRAM_TPB, or any with WIDE). `state`: [0] 1 once converged, [1] the
    epochs run so far (UInt32 bits), [2] coef_max and [3] diff_max of the last epoch run.
    After convergence the remaining epochs do no work (the barriers stay
    unconditional so every thread takes the same path). A launch that
    starts converged returns at once (lane n2-cd-qn-glm-loops): every thread
    reads the same `state[0]` word, written by an earlier launch, so the
    whole block leaves before its first barrier and the host can queue
    CD_IDN_GRAM_POLL launches between reads. No stored word changes.

    RANDOM (lane w689, scikit-learn's selection='random'; the launch chooses the instantiation once per fit): visit
    `jj` of an epoch updates coordinate `cd_random_coordinate(seed, 0, epoch, jj, p)` (solver/impl/cd_selection.mojo,
    with replacement) instead of `jj`; every thread computes the same word, so the block takes the same path. The
    epoch is the fit's own count: `state[1]` read at entry (before any thread of this launch writes it) plus the
    live epochs of this launch, so a resumed launch draws on from where the last one stopped. `seed_in` carries the
    seed's low 32 bits; the cyclic instantiation (RANDOM False) never reads it and compiles to the words it ran
    before.

    WIDE (lane w742, more columns than the block has threads; the launch chooses the instantiation once per fit):
    thread t holds coordinates t, t + CD_IDN_GRAM_TPB, ..., whose q words stay in `q` (each read and written by its
    one thread only) instead of one register. Every q word goes through the statements of the narrow form in the same
    order, so the split decides no bit and the host column has one form. WIDE False keeps its q words in registers, as
    before.

    The block reads ROW j of G (audit w742a), neighbouring words, as scikit-learn's `_axpy(..., &Q[j, 0], ...)` does:
    X^T X is symmetric to the bit (the two cells fold the same products), and a given matrix that is not symmetric is
    read as scikit-learn reads it, and as the warm start's G w does (`cd_warm_residual`)."""
    var tid = Int(thread_idx.x)
    var p = Int(p_in)
    if state.unsafe_load(0) != Float32(0.0):
        return
    var ep0 = 0
    comptime if RANDOM:
        ep0 = Int(bitcast[DType.uint32](state.unsafe_load(1)))
    # sh: 0 delta, 1 coef_max, 2 diff_max, 3 done
    var sh = stack_allocation[
        4, Scalar[DType.float32], address_space = AddressSpace.SHARED
    ]()
    var qk = Float32(0.0)
    comptime if not WIDE:
        if tid < p:
            qk = ftz(q.unsafe_load(tid))
    if tid == 0:
        sh[unsafe_offset = 0] = Float32(0.0)
        sh[unsafe_offset = 1] = Float32(0.0)
        sh[unsafe_offset = 2] = Float32(0.0)
        sh[unsafe_offset = 3] = state.unsafe_load(0)
    barrier()
    var e = 0
    while e < Int(epochs_in):
        var live = sh[unsafe_offset = 3] == Float32(0.0)
        barrier()
        if live and tid == 0:
            sh[unsafe_offset = 1] = Float32(0.0)
            sh[unsafe_offset = 2] = Float32(0.0)
        for jj in range(p):
            var j = jj
            comptime if RANDOM:
                j = cd_random_coordinate(Int(seed_in) & 0xFFFFFFFF, 0, ep0 + e, jj, p)
            var owner = j
            comptime if WIDE:
                owner = j % CD_IDN_GRAM_TPB
            if live and tid == owner:
                comptime if WIDE:
                    qk = ftz(q.unsafe_load(j))
                var old = ftz(coef.unsafe_load(j))
                var c = ftz(identical_mul_add(ftz(g.unsafe_load(j * p + j)), old, qk))
                var r: Float32
                if c > l1_alpha:
                    r = c - l1_alpha
                elif c < l1_floor:
                    r = c + l1_alpha
                else:
                    r = Float32(0.0)
                var sq = ftz(squared.unsafe_load(j))
                if sq > CD_SQUARED_GUARD:
                    r = r / sq
                else:
                    r = Float32(0.0)
                r = ftz(r)
                var diff = ftz(abs(old - r))
                if sh[unsafe_offset = 2] < diff:
                    sh[unsafe_offset = 2] = diff
                var absv = abs(r)
                if sh[unsafe_offset = 1] < absv:
                    sh[unsafe_offset = 1] = absv
                coef.unsafe_store(j, r)
                sh[unsafe_offset = 0] = ftz(old - r)
            barrier()
            if live and tid < p:
                comptime if WIDE:
                    var delta = sh[unsafe_offset = 0]
                    var row = j * p
                    for k in range(tid, p, CD_IDN_GRAM_TPB):
                        q.unsafe_store(
                            k, ftz(identical_mul_add(delta, ftz(g.unsafe_load(row + k)), ftz(q.unsafe_load(k))))
                        )
                else:
                    qk = ftz(
                        identical_mul_add(
                            sh[unsafe_offset = 0], ftz(g.unsafe_load(j * p + tid)), qk
                        )
                    )
            barrier()
        if live and tid == 0:
            var cmax = sh[unsafe_offset = 1]
            var dmax = sh[unsafe_offset = 2]
            # lane/review-fixes: the epoch count is an integer (UInt32 bits
            # in the float32 slot); a Float32 counter stops at 2^24.
            state.unsafe_store(
                1, bitcast[DType.float32](bitcast[DType.uint32](state.unsafe_load(1)) + UInt32(1))
            )
            state.unsafe_store(2, cmax)
            state.unsafe_store(3, dmax)
            # a CANDIDATE stop (lane w520-s1a): the host computes the duality gap and resets state[0] to go on
            if cd_sweep_candidate(cmax, dmax, tol):
                sh[unsafe_offset = 3] = Float32(1.0)
                state.unsafe_store(0, Float32(1.0))
        barrier()
        e += 1
    comptime if not WIDE:
        if tid < p:
            q.unsafe_store(tid, qk)


def cd_idn_gram_launch[RANDOM: Bool](
    ctx: DeviceContext, mut gram: DeviceBuffer[DType.float32], mut q: DeviceBuffer[DType.float32],
    mut coef: DeviceBuffer[DType.float32], mut squared: DeviceBuffer[DType.float32],
    mut state: DeviceBuffer[DType.float32], n_cols: Int, n_epochs: Int, l1_alpha: Float32, l1_floor: Float32,
    tol: Float32, seed_word: Int32,
) raises:
    """One launch of the Gram sweeps: the narrow or the wide instantiation by the columns (lane w742), one integer
    compare per launch of up to CD_IDN_GRAM_EPOCHS sweeps, none in the kernel."""
    if n_cols > CD_IDN_GRAM_TPB:
        ctx.enqueue_function[cd_idn_gram_sweep_kernel[RANDOM, True]](
            gram.unsafe_ptr(), q.unsafe_ptr(), coef.unsafe_ptr(), squared.unsafe_ptr(), state.unsafe_ptr(),
            Int32(n_cols), Int32(n_epochs), l1_alpha, l1_floor, tol, seed_word,
            grid_dim=(1, 1, 1), block_dim=(CD_IDN_GRAM_TPB, 1, 1),
        )
    else:
        ctx.enqueue_function[cd_idn_gram_sweep_kernel[RANDOM, False]](
            gram.unsafe_ptr(), q.unsafe_ptr(), coef.unsafe_ptr(), squared.unsafe_ptr(), state.unsafe_ptr(),
            Int32(n_cols), Int32(n_epochs), l1_alpha, l1_floor, tol, seed_word,
            grid_dim=(1, 1, 1), block_dim=(CD_IDN_GRAM_TPB, 1, 1),
        )


# ===========================================================================
# fast-kernels2 (2026-12-07): THE MULTI-DEVICE `fast` COORDINATE DESCENT
# ===========================================================================
#
# A `fast` library given more than one device (MOJOLEARN_SOLVER_DEVICE_COUNT
# > 1, the plan cd_fit_traced reads once per fit) runs the covariance form
# of the same cyclic algorithm: G = X^T X by `fast_gram_output_rows` (whole
# output-row blocks, one per device, the build's one-device fast `gemm_nt`
# per owner, blocks back to the root), q = X^T y by `gemv_n` on the root,
# then the Gram sweeps on the root device below. The update is
# cd_update_coef's (SoftThreshold(x_j . (residual + old x_j), l1_alpha) /
# squared[j], the same guard, the same strict-`<` maxima and stopping test)
# with x_j . residual carried as q, exactly CD_IDN_GRAM's algorithm without
# its pinned rounding (plain multiply-add, no ftz), and with no column cap:
# thread t owns q[k] for k = t, t + TPB, ... and reads row j of the
# symmetric G (coalesced). A one-device plan never reaches it (one Bool test
# per fit in cd_fit_traced, outside every loop); IDENTICAL never compiles it.
comptime CD_FAST_MG_TPB = 256


def cd_fast_gram_sweep_kernel[RANDOM: Bool](
    g: MutPointer[Float32, MutAnyOrigin],
    q: MutPointer[Float32, MutAnyOrigin],
    coef: MutPointer[Float32, MutAnyOrigin],
    squared: MutPointer[Float32, MutAnyOrigin],
    state: MutPointer[Float32, MutAnyOrigin],
    p_in: Int32,
    epochs_in: Int32,
    l1_alpha: Float32,
    l1_floor: Float32,
    tol: Float32,
    seed_in: Int32,
):
    """Up to `epochs_in` Gram sweeps in ONE block (any n_cols). `state` as
    cd_idn_gram_sweep_kernel's: [0] 1 once converged, [1] epochs run (UInt32
    bits), [2] coef_max, [3] diff_max of the last epoch. A launch that starts
    converged returns at entry (every thread reads the same word); barriers
    stay unconditional inside the block. RANDOM (lane w689, selection='random'): the coordinate of each visit is
    drawn as cd_idn_gram_sweep_kernel's RANDOM instantiation draws it (the same epoch count, the same draw); the
    cyclic instantiation never reads `seed_in`."""
    var tid = Int(thread_idx.x)
    var nt = Int(block_dim.x)
    var p = Int(p_in)
    if state.unsafe_load(0) != Float32(0.0):
        return
    var ep0 = 0
    comptime if RANDOM:
        ep0 = Int(bitcast[DType.uint32](state.unsafe_load(1)))
    # sh: 0 delta, 1 coef_max, 2 diff_max, 3 done
    var sh = stack_allocation[
        4, Scalar[DType.float32], address_space = AddressSpace.SHARED
    ]()
    if tid == 0:
        sh[unsafe_offset = 0] = Float32(0.0)
        sh[unsafe_offset = 1] = Float32(0.0)
        sh[unsafe_offset = 2] = Float32(0.0)
        sh[unsafe_offset = 3] = state.unsafe_load(0)
    barrier()
    var e = 0
    while e < Int(epochs_in):
        var live = sh[unsafe_offset = 3] == Float32(0.0)
        barrier()
        if live and tid == 0:
            sh[unsafe_offset = 1] = Float32(0.0)
            sh[unsafe_offset = 2] = Float32(0.0)
        barrier()
        for jj in range(p):
            var j = jj
            comptime if RANDOM:
                j = cd_random_coordinate(Int(seed_in) & 0xFFFFFFFF, 0, ep0 + e, jj, p)
            # q[j]'s owner updates coordinate j (it wrote q[j] last)
            if live and tid == j % nt:
                var old = coef.unsafe_load(j)
                var c = q.unsafe_load(j) + g.unsafe_load(j * p + j) * old
                var r: Float32
                if c > l1_alpha:
                    r = c - l1_alpha
                elif c < l1_floor:
                    r = c + l1_alpha
                else:
                    r = Float32(0.0)
                var sq = squared.unsafe_load(j)
                if sq > CD_SQUARED_GUARD:
                    r = r / sq
                else:
                    r = Float32(0.0)
                var diff = abs(old - r)
                if sh[unsafe_offset = 2] < diff:
                    sh[unsafe_offset = 2] = diff
                var absv = abs(r)
                if sh[unsafe_offset = 1] < absv:
                    sh[unsafe_offset = 1] = absv
                coef.unsafe_store(j, r)
                sh[unsafe_offset = 0] = old - r
            barrier()
            var delta = sh[unsafe_offset = 0]
            if live and delta != Float32(0.0):
                # G is symmetric: row j is column j, read contiguously
                var k = tid
                while k < p:
                    q.unsafe_store(k, q.unsafe_load(k) + delta * g.unsafe_load(j * p + k))
                    k += nt
            barrier()
        if live and tid == 0:
            var cmax = sh[unsafe_offset = 1]
            var dmax = sh[unsafe_offset = 2]
            state.unsafe_store(
                1, bitcast[DType.float32](bitcast[DType.uint32](state.unsafe_load(1)) + UInt32(1))
            )
            state.unsafe_store(2, cmax)
            state.unsafe_store(3, dmax)
            # a CANDIDATE stop (lane w520-s1a): the host computes the duality gap and resets state[0] to go on
            if cd_sweep_candidate(cmax, dmax, tol):
                sh[unsafe_offset = 3] = Float32(1.0)
                state.unsafe_store(0, Float32(1.0))
        barrier()
        e += 1


def cd_fast_multi_device_fit(
    plan: DevicePlan,
    ctx: DeviceContext,
    mut x: DeviceBuffer[DType.float32],
    n_rows: Int,
    n_cols: Int,
    mut labels: DeviceBuffer[DType.float32],
    mut coef: DeviceBuffer[DType.float32],
    mut squared: DeviceBuffer[DType.float32],
    epochs: Int,
    l1_alpha: Float32,
    tol: Float32,
    l2_alpha: Float32,
    positive: Bool = False,
    warm: Bool = False,
    shuffle: Bool = False,
    seed: Int = 0,
) raises -> Tuple[Int, Float64]:
    """`shuffle` (lane w689, selection='random'): the sweep kernel's RANDOM instantiation, seeded by `seed`'s low 32
    bits, chosen once per launch from the one Bool of the fit.

    The covariance form above; returns the epochs run and the duality gap of
    the last check (scikit-learn's stopping rule, `cd_sweep_candidate` /
    `cd_gap_gram`; lane w520-s1a). `x` is the
    column-major n_rows x n_cols design (already centered when the fit has
    an intercept), i.e. a row-major n_cols x n_rows `xt`; `squared` holds
    colnorm + l2_alpha; `coef` starts at zero (residual = labels), or under `warm` (lane w659, warm_start=True) at
    the caller's coefficients, and then q starts at X^T y - G w (one product of the Gram with w and one axpy of -1,
    once per fit; the sweep kernel is not touched)."""
    var p = n_cols
    var gram = ctx.enqueue_create_buffer[DType.float32](p * p)
    var gq = ctx.enqueue_create_buffer[DType.float32](p)
    var gst = ctx.enqueue_create_buffer[DType.float32](4)
    var h_gst = ctx.enqueue_create_host_buffer[DType.float32](4)
    if not fast_gram_output_rows(plan, ctx, gram, x, p, n_rows):
        # one column (m < 2): the root's own product
        var x_b = x.create_sub_buffer[DType.float32](0, p * n_rows)
        gemm_nt(ctx, gram, x, x_b, p, p, n_rows)
        _ = x_b^
    gemv_n(ctx, gq, x, labels, p, n_rows)
    ctx.enqueue_memset(gst, Float32(0.0))
    # scikit-learn's stopping rule (lane w520-s1a): q0 = X^T y kept beside the kernel's q (= X^T r), ||y||^2 once
    var gq0 = ctx.enqueue_create_buffer[DType.float32](p)
    ctx.enqueue_copy(dst_buf=gq0, src_buf=gq)
    if warm:
        # lane w659: q = X^T y - G w for the starting coefficients (G symmetric: the row-major product is G w)
        var gw = ctx.enqueue_create_buffer[DType.float32](p)
        var minus_one = ctx.enqueue_create_buffer[DType.float32](1)
        ctx.enqueue_memset(minus_one, Float32(-1.0))
        gemv_n(ctx, gw, gram, coef, p, p)
        axpy_device_alpha(ctx, gq, gw, 0, minus_one, 0, p)
        ctx.synchronize()
        _ = gw^
        _ = minus_one^
    var yy = cd_label_norm2(ctx, labels, n_rows)
    var tol_s = identical_mul64(Float64(tol), yy)
    var gap = 0.0
    var gap_at = -1
    var n_iter = 0
    var queued = 0
    var l1_floor = cd_l1_floor(l1_alpha, positive)  # lane w643: once per fit
    var seed_word = cd_seed_word(seed)  # lane w689: once per fit (read by the RANDOM instantiation only)
    # lane w659a: scikit-learn 1.9.1 enet_coordinate_descent_gram checks the start's gap before its first sweep
    # (`if 0 <= gap <= tol: return ..., 0`); a warm fit only: a converged start runs no sweep
    var sweep_cap = epochs
    if warm:
        gap = cd_gap_gram(ctx, gq, gq0, coef, p, yy, l1_alpha, l2_alpha, positive)
        gap_at = n_iter
        if gap >= 0.0 and gap <= tol_s:
            sweep_cap = 0
    while n_iter < sweep_cap:
        var launches = 0
        while launches < CD_IDN_GRAM_POLL and queued < epochs:  # driver-loop: over launches of CD_IDN_GRAM_EPOCHS epochs; the device freezes at convergence
            var e_here = epochs - queued
            if e_here > CD_IDN_GRAM_EPOCHS:
                e_here = CD_IDN_GRAM_EPOCHS
            if shuffle:
                # lane w689 (selection='random'): the drawing instantiation; one Bool per launch of
                # CD_IDN_GRAM_EPOCHS epochs, the fit's own word
                ctx.enqueue_function[cd_fast_gram_sweep_kernel[True]](
                    gram.unsafe_ptr(), gq.unsafe_ptr(), coef.unsafe_ptr(),
                    squared.unsafe_ptr(), gst.unsafe_ptr(), Int32(p),
                    Int32(e_here), l1_alpha, l1_floor, tol, seed_word,
                    grid_dim=(1, 1, 1), block_dim=(CD_FAST_MG_TPB, 1, 1),
                )
            else:
                ctx.enqueue_function[cd_fast_gram_sweep_kernel[False]](
                    gram.unsafe_ptr(), gq.unsafe_ptr(), coef.unsafe_ptr(),
                    squared.unsafe_ptr(), gst.unsafe_ptr(), Int32(p),
                    Int32(e_here), l1_alpha, l1_floor, tol, seed_word,
                    grid_dim=(1, 1, 1), block_dim=(CD_FAST_MG_TPB, 1, 1),
                )
            queued += e_here
            launches += 1
        ctx.enqueue_copy(dst_ptr=h_gst.unsafe_ptr(), src_buf=gst)
        ctx.synchronize()
        n_iter = Int(bitcast[DType.uint32](h_gst.unsafe_ptr().unsafe_load(1)))
        if h_gst.unsafe_ptr().unsafe_load(0) != Float32(0.0):
            # a candidate sweep: the gap decides; not converged, clear the flag and go on from it
            gap = cd_gap_gram(ctx, gq, gq0, coef, p, yy, l1_alpha, l2_alpha, positive)
            gap_at = n_iter
            if gap < tol_s:
                break
            h_gst.unsafe_ptr().unsafe_store(0, Float32(0.0))
            ctx.enqueue_copy(dst_buf=gst, src_ptr=h_gst.unsafe_ptr())
            queued = n_iter
            continue
        n_iter = queued
    if gap_at != n_iter:
        gap = cd_gap_gram(ctx, gq, gq0, coef, p, yy, l1_alpha, l2_alpha, positive)  # the last sweep's gap (scikit-learn's)
    ctx.synchronize()
    _ = gram^
    _ = gq^
    _ = gq0^
    _ = gst^
    _ = h_gst^
    return (n_iter, gap)


@fieldwise_init
struct CdLaunch(Copyable, Movable, ImplicitlyCopyable):
    """SCHEDULING knobs. `dot_plan < 0` lets the gemm lane's dispatcher pick
    (production); the gates name plans. `axpy_tpb` must be a multiple of the
    lane width a backend needs for a full block; 256 and 64 are the gates'."""

    var axpy_tpb: Int
    var axpy_two_d_grid: Bool
    var dot_plan: Int

    @staticmethod
    def default() -> Self:
        return Self(AXPY_TPB, False, -1)


def cd_remember_coef_kernel(
    conv: MutPointer[Float32, MutAnyOrigin],
    coef: MutPointer[Float32, MutAnyOrigin],
    ci_in: Int32,
):
    """`raft::copy(&(convStateLoc->coef), coef_loc, 1, stream)`, `cd.cuh:198`:
    one float moved on the device, no arithmetic."""
    conv.unsafe_store(0, coef.unsafe_load(Int(ci_in)))


def cd_update_coef_kernel(
    coef: MutPointer[Float32, MutAnyOrigin],
    ci_in: Int32,
    squared: MutPointer[Float32, MutAnyOrigin],
    conv: MutPointer[Float32, MutAnyOrigin],
    l1_alpha: Float32,
    l1_floor: Float32,
):
    """The launch; the body is `cd_update_coef` (lane/linear-apple2: the
    three-launch coordinate calls the body from its fold kernel; a kernel
    called from another kernel crashes the Metal AIR pass)."""
    cd_update_coef(coef, ci_in, squared, conv, l1_alpha, l1_floor)


@always_inline
def cd_update_coef(
    coef: MutPointer[Float32, MutAnyOrigin],
    ci_in: Int32,
    squared: MutPointer[Float32, MutAnyOrigin],
    conv: MutPointer[Float32, MutAnyOrigin],
    l1_alpha: Float32,
    l1_floor: Float32,
):
    """`cdUpdateCoefKernel`, `cd.cuh:51-68`, launched `<<<1, 1>>>`.
    `conv` is `ConvState{coef, coefMax, diffMax}` as three floats. `l1_floor`
    is -l1_alpha, or CD_POSITIVE_FLOOR under positive=True (`cd_l1_floor`)."""
    var ci = Int(ci_in)
    # Row 10: operands flushed on load (bit-inert on an FTZ backend, and the
    # caller's warm-start `coef` is the one input this kernel reads raw).
    var c = ftz(coef.unsafe_load(ci))
    var r: Float32
    comptime if SAB_SOFT_SWAP:
        if c > l1_alpha:
            r = -(l1_alpha - c)
        elif c < l1_floor:
            r = l1_alpha + c
        else:
            r = Float32(0.0)
    else:
        if c > l1_alpha:
            r = c - l1_alpha
        elif c < l1_floor:
            r = c + l1_alpha
        else:
            r = Float32(0.0)
    var sq = ftz(squared.unsafe_load(ci))
    if sq > CD_SQUARED_GUARD:
        r = r / sq
    else:
        r = Float32(0.0)
    # Row 10: the quotient is a seam (the next axpy's alpha, the card, the
    # host's |coef| test), so it gets its own flushed local.
    r = ftz(r)
    # IDENTITY_PATHS row 39 (signed zero, NaN). `r` CAN be -0.0 here: a
    # negative quotient below the normal floor flushes to a SIGNED zero
    # (Apple's hardware and `ftz` agree, row 10), and it is stored to
    # `coef` and negated into `conv[0]` as the IEEE bits it is -- negation
    # and the flush are vendor-invariant, `check_cd_signed_zero_
    # coefficients` plants both zeros and compares the card bit for bit.
    # The two folds below NEVER see a -0.0 or a NaN as a candidate that
    # could win: `abs()` clears the sign bit, so both candidates are +0.0
    # or positive; the seed is the +0.0 `enqueue_memset` wrote; the compare
    # is a STRICT `<`, so on a +0.0/+0.0 tie the SEED (the earlier value)
    # survives by position, not by a vendor's `max`, and a NaN candidate
    # (`x < NaN` is false) never enters. No hardware max/min is spelled.
    var diff = ftz(abs(ftz(conv.unsafe_load(0)) - r))
    if conv.unsafe_load(2) < diff:
        conv.unsafe_store(2, diff)
    var absv = abs(r)
    comptime if SAB_ZERO_FOLD_MAX or SAB_ZERO_FOLD_MAX_SWAPPED:
        var cand = absv
        if r == Float32(0.0):
            cand = r  # the SIGNED zero becomes a candidate
        comptime if SAB_ZERO_FOLD_MAX:
            conv.unsafe_store(1, max(conv.unsafe_load(1), cand))
        else:
            conv.unsafe_store(1, max(cand, conv.unsafe_load(1)))
    else:
        if conv.unsafe_load(1) < absv:
            conv.unsafe_store(1, absv)
    conv.unsafe_store(0, -r)
    coef.unsafe_store(ci, r)


def add_scalar_cols_kernel(
    v: MutPointer[Float32, MutAnyOrigin], n_in: Int32, s: Float32
):
    """`raft::linalg::addScalar(squared, squared, l2_alpha, n_cols)`,
    `cd.cuh:173`."""
    var i = Int(block_dim.x) * Int(block_idx.x) + Int(thread_idx.x)
    if i < Int(n_in):
        v.unsafe_store(i, ftz(v.unsafe_load(i) + s))


def cd_fit(
    ctx: DeviceContext,
    mut x: DeviceBuffer[DType.float32],
    n_rows: Int,
    n_cols: Int,
    mut labels: DeviceBuffer[DType.float32],
    mut coef: DeviceBuffer[DType.float32],
    fit_intercept: Bool,
    epochs: Int,
    loss: Int,
    alpha: Float32,
    l1_ratio: Float32,
    shuffle: Bool,
    tol: Float32,
    has_sample_weight: Bool = False,
    positive: Bool = False,
    seed: Int = 0,
) raises -> Tuple[Int, Float32]:
    """`cdFit(handle, input, n_rows, n_cols, labels, coef, intercept,
    fit_intercept, epochs, loss, alpha, l1_ratio, shuffle, tol,
    sample_weight)`. Returns `(n_iter, intercept)`. `positive` (scikit-learn's
    positive=True) keeps every coefficient >= 0 (`cd_l1_floor`). `shuffle` (scikit-learn's selection='random', lane
    w689) draws each visit's coordinate from `seed` (`cd_fit_traced`).

    `x` is column-major `n_rows x n_cols`; `coef` holds `n_cols` floats and
    is READ AS THE STARTING POINT (theirs does not zero it; cuML's Python
    passes `cp.zeros`, and a caller here must do the same). `x` and `labels`
    are MUTATED IN PLACE under `fit_intercept` (centered, then un-centered
    by `postProcessData`, which does not restore the bits exactly -- see
    `solver/impl/glm/preprocess.mojo`).
    """
    var tr = IdentityTrace.disabled()
    var res = ctx.enqueue_create_buffer[DType.float32](1)
    var out = cd_fit_traced(
        ctx, x, n_rows, n_cols, labels, coef, fit_intercept, epochs, loss,
        alpha, l1_ratio, shuffle, tol, has_sample_weight, tr, "cd",
        CdLaunch.default(), res, False, False, positive, CD_PRECOMPUTE_AUTO, False, seed,
    )
    _ = res^
    return (out[0], out[1])


def cd_fit_traced(
    ctx: DeviceContext,
    mut x: DeviceBuffer[DType.float32],
    n_rows: Int,
    n_cols: Int,
    mut labels: DeviceBuffer[DType.float32],
    mut coef: DeviceBuffer[DType.float32],
    fit_intercept: Bool,
    epochs: Int,
    loss: Int,
    alpha: Float32,
    l1_ratio: Float32,
    shuffle: Bool,
    tol: Float32,
    has_sample_weight: Bool,
    mut trace: IdentityTrace,
    prefix: String,
    launch: CdLaunch,
    mut residual_out: DeviceBuffer[DType.float32],
    want_residual: Bool,
    row_major: Bool = False,
    positive: Bool = False,
    precompute: Int = CD_PRECOMPUTE_AUTO,
    warm: Bool = False,
    seed: Int = 0,
    given_gram: Optional[List[Float32]] = None,
) raises -> Tuple[Int, Float32, Float64, Bool]:
    """Plan-less entry: reads the solver plan once and forwards."""
    return cd_fit_traced(
        device_plan_current("MOJOLEARN_SOLVER_DEVICE_COUNT"),
        ctx, x, n_rows, n_cols, labels, coef, fit_intercept, epochs, loss,
        alpha, l1_ratio, shuffle, tol, has_sample_weight, trace, prefix,
        launch, residual_out, want_residual, row_major, positive, precompute, warm, seed, given_gram,
    )


def cd_fit_traced(
    plan: DevicePlan,
    ctx: DeviceContext,
    mut x: DeviceBuffer[DType.float32],
    n_rows: Int,
    n_cols: Int,
    mut labels: DeviceBuffer[DType.float32],
    mut coef: DeviceBuffer[DType.float32],
    fit_intercept: Bool,
    epochs: Int,
    loss: Int,
    alpha: Float32,
    l1_ratio: Float32,
    shuffle: Bool,
    tol: Float32,
    has_sample_weight: Bool,
    mut trace: IdentityTrace,
    prefix: String,
    launch: CdLaunch,
    mut residual_out: DeviceBuffer[DType.float32],
    want_residual: Bool,
    row_major: Bool = False,
    positive: Bool = False,
    precompute: Int = CD_PRECOMPUTE_AUTO,
    warm: Bool = False,
    seed: Int = 0,
    given_gram: Optional[List[Float32]] = None,
) raises -> Tuple[Int, Float32, Float64, Bool]:
    """`cdFit` with a stage card, a scheduling surface and the residual
    handed out; returns (n_iter, intercept, the last duality gap, whether a given Gram matrix was put aside because
    the fit centered the columns). The dispatch guards first, in their order.

    `given_gram` (lane w732, scikit-learn's precompute given as an array): the n_cols x n_cols Gram matrix of the design
    this solver sees, read under precompute = CD_PRECOMPUTE_GIVEN only, by scikit-learn's rule
    (solver/impl/cd_gram_rule.mojo CD_PRECOMPUTE_GIVEN): with fit_intercept and a column mean that is not 0 it is put
    aside and the fit goes on as 'auto' (the fourth answer True: the caller warns); else one element is checked
    against the design's own, refused in scikit-learn's words, and the IDENTICAL Gram sweeps read the given matrix in
    place of X^T X, its diagonal in place of the column norms. A `fast` build checks it and takes its own route, as for
    True. A fit given none (every other `precompute`) tests one Int and runs the words it ran before.

    `shuffle` (lane w689, scikit-learn's selection='random'; cuML's shuffle): visit `pos` of epoch `e` updates the
    coordinate `cd_random_coordinate(seed, 0, e, pos, n_cols)` (solver/impl/cd_selection.mojo: uniform with
    replacement, Mojolearn's own Philox stream, a pure function of integers, so every column draws the same order),
    `seed` the estimator's random_state. The choice is made ONCE PER FIT: the Gram sweep kernels launch their RANDOM
    instantiation (each thread draws the visit's coordinate itself); the host driver loops of the row sweeps and of
    the fast Apple grid refill their one order list (`ri`, allocated once per fit) at the top of each epoch of a
    random fit only. A random fit takes the one-coordinate-at-a-time row form (the in-place update of
    `cd_update_coef_kernel`): the fused and the two-step row forms double-buffer the coefficients by epoch and read
    each coordinate's value from the epoch's start, which holds only when every coordinate is visited exactly once
    per epoch (the cyclic order); the route rule (Gram or rows) is unchanged. A cyclic fit (the default) compiles
    the Gram kernels to their old words and its row sweeps read the identity order as before.

    `warm` (lane w659, scikit-learn's warm_start=True): `coef` holds the starting coefficients (the previous fit's,
    uploaded by the caller) instead of zeros. Every route sets its start state up ONCE from them, before its sweeps,
    as scikit-learn's `_cd_fast.pyx` does (`R = y - X w` from the initial w): the row sweeps and the IDENTICAL Gram
    sweeps take the residual y - X w (`cd_warm_residual`: the predict product and one axpy; the Gram sweeps then
    start q at X^T r), the fast Apple grid Gram starts c = X^T y - G w on the host, the fast multi-device covariance
    form q = X^T y - G w on the device. The sweep kernels are not touched: each already reads the coefficients and
    the residual (or q) it is given and assumes nothing about them at entry. A cold fit (the default) tests the
    one Bool at each place and runs the words it ran before.

    `precompute` (lane w643b; three-valued, lane w643a: solver/impl/cd_gram_rule.mojo CD_PRECOMPUTE_*), read once
    per fit where the route is chosen: True the IDENTICAL Gram sweeps at every width
    (`cd_idn_gram_shape`), False never a Gram route (the IDENTICAL Gram
    sweeps, the fast Apple grid Gram; the fast multi-device covariance form refuses it), 'auto' (the default) the
    work rule, the route of every fit before the parameter.

    `positive` (lane w643, scikit-learn's positive=True): every coefficient is kept >= 0 by the soft-threshold's
    floor (`cd_l1_floor`, one value per fit handed to every sweep kernel) and the duality gap's dual norm is the
    signed largest XtA word; every route below takes it, the default fit compiles to the same words as before.

    `row_major` (lane/apple-fast-linear, -D MOJOLEARN_CD_FAST_ROWMAJOR): `x`
    is the caller's ROW-MAJOR design; only the CD_FAST_GRAM grid path reads
    it (the kernels above), so it is refused by name everywhere else."""
    if row_major:
        comptime if not CD_FAST_GRAM:
            raise Error(
                "cd_fit: a row-major design is served only by the FAST Apple"
                " Gram path (CD_FAST_GRAM); hand the column-major design"
            )
        if (
            trace.enabled
            or want_residual
            or precompute == CD_PRECOMPUTE_FALSE  # lane w643a: False forbids the Gram path this design needs
            or n_cols > CD_GRAM_MAX_COLS
            or n_rows < 4 * n_cols
        ):
            raise Error(
                "cd_fit: a row-major design needs the Gram path: no trace, no"
                " residual, precompute not False, n_cols <= " + String(CD_GRAM_MAX_COLS)
                + " and n_rows >= 4 n_cols"
            )
    if n_cols <= 0:
        raise Error(
            "Parameter n_cols: number of columns cannot be less than one"
        )
    if n_rows <= 1:
        raise Error("Parameter n_rows: number of rows cannot be less than two")
    if loss != LOSS_SQRD_LOSS:
        raise Error(
            "Parameter loss: Only SQRT_LOSS function is supported for now"
            " (got " + loss_funct_name(loss) + ")"
        )
    if has_sample_weight:
        raise Error(
            "Parameter sample_weight: REFUSED BY NAME; the weighted coordinate"
            " descent is not implemented, so fit without sample_weight"
        )
    # lane w689: shuffle (selection='random') is served (the refusal that stood here, "REFUSED BY NAME (cuML
    # selection='random')", is gone: the draw is Mojolearn's own counter-based stream, not std::shuffle)
    if alpha < Float32(0.0):
        raise Error("Expected alpha >= 0, got " + String(alpha))
    if l1_ratio < Float32(0.0) or l1_ratio > Float32(1.0):
        raise Error(
            "Expected 0.0 <= l1_ratio <= 1.0, got " + String(l1_ratio)
        )
    # ======================================================================
    # DEVIATION 613 -- non-finite `alpha`, NaN `l1_ratio`, NaN `tol`
    # ======================================================================
    # WHAT THEIRS DOES: cuML's Python guards (`elastic_net.py:199-206`,
    # mirrored just above) are `alpha < 0` and `l1_ratio < 0 or > 1`, both
    # FALSE for a NaN, and nothing bounds `alpha` above; a NaN `alpha` or
    # `l1_ratio` makes `l1_alpha`/`l2_alpha` NaN (`cd.cuh:168-169`), every
    # `coef > l1_alpha` false and every coefficient 0, and an `alpha` of
    # +inf at `l1_ratio = 1` makes `l2_alpha = 0 * inf = NaN`. A NaN `tol`
    # never stops (`cd.cuh:236`, both tests false). The fit runs and
    # returns zeros or runs out the epochs.
    # WHAT OURS DOES: refuses each BY NAME. The guard's intent is "a
    # nonnegative number", and a NaN is not one; with these three refused,
    # `cd.l1_alpha`/`cd.l2_alpha` are products of finite operands (finite or
    # +inf, never NaN) and no PARAMETER can put a NaN on the card -- only
    # data can, and DEVIATION 612 (`solver/checks/record_canon.mojo`)
    # canonicalizes that at the record.
    # MEASURED: `check_cd_refuses_by_name` (alpha=NaN, alpha=inf,
    # l1_ratio=NaN, tol=NaN each raise naming the parameter).
    # ======================================================================
    if alpha != alpha or alpha - alpha != Float32(0.0):
        raise Error(
            "Parameter alpha: must be a finite number, got " + String(alpha)
        )
    if l1_ratio != l1_ratio:
        raise Error("Parameter l1_ratio: must not be NaN")
    if tol != tol:
        raise Error("Parameter tol: must not be NaN")

    trace.header(
        String("cdFit n_rows=") + String(n_rows) + " n_cols=" + String(n_cols)
        + " fit_intercept=" + String(fit_intercept) + " epochs="
        + String(epochs) + " alpha=" + String(alpha) + " l1_ratio="
        + String(l1_ratio) + " tol=" + String(tol)
        + (String(" shuffle=true seed=") + String(seed) if shuffle else String(" shuffle=false"))
    )
    # DEVIATION 612: every float stage is hashed through a NaN-canonicalized
    # COPY (`solver/checks/record_canon.mojo`); the scratch is sized for
    # the largest stage (`x`) and is one float when the trace is off.
    var canon_n = n_rows * n_cols
    if canon_n < 3:
        canon_n = 3
    if not trace.enabled:
        canon_n = 1
    var canon_ws = ctx.enqueue_create_buffer[DType.float32](canon_n)
    record_device_canon(ctx, trace, prefix + ".input.x", x, n_rows * n_cols, canon_ws)
    record_device_canon(ctx, trace, prefix + ".input.y", labels, n_rows, canon_ws)

    var residual = ctx.enqueue_create_buffer[DType.float32](n_rows)
    var squared = ctx.enqueue_create_buffer[DType.float32](n_cols)
    var mu_input = ctx.enqueue_create_buffer[DType.float32](n_cols)
    var mu_labels = ctx.enqueue_create_buffer[DType.float32](1)
    # The profile dot's scratch (IDENTICAL arm; 1 float and unused under
    # FAST) and the ones vector the means are dotted against.
    var ws_rows = ctx.enqueue_create_buffer[DType.float32](
        profile_dot_workspace_floats(n_rows)
    )
    var ws_cols = ctx.enqueue_create_buffer[DType.float32](
        profile_dot_workspace_floats(n_cols)
    )
    var ones = ctx.enqueue_create_buffer[DType.float32](n_rows)
    ctx.enqueue_memset(ones, Float32(1.0))
    ctx.enqueue_memset(ws_rows, Float32(0.0))
    ctx.enqueue_memset(ws_cols, Float32(0.0))
    var held_dots = List[DotShard]()  # the split dots' shards (`profile_dot_into`); empty on one device

    if fit_intercept and not row_major:
        pre_process_data(
            ctx, x, n_rows, n_cols, labels, mu_input, mu_labels,
            fit_intercept, ones, ws_rows, held_dots, launch.dot_plan,
        )
        record_device_canon(ctx, trace, prefix + ".mu_input", mu_input, n_cols, canon_ws)
        record_device_canon(ctx, trace, prefix + ".mu_labels", mu_labels, 1, canon_ws)

    # lane w732: a given Gram matrix, decided once per fit (the docstring); every other fit pays this one compare
    var route = precompute
    var put_aside = False
    if precompute == CD_PRECOMPUTE_GIVEN:
        if not given_gram or len(given_gram.value()) != n_cols * n_cols:
            raise Error("cd_fit: a given Gram matrix holds n_cols x n_cols float32 words")
        if fit_intercept and not cd_gram_means_are_zero(_cd_host_words(ctx, mu_input, n_cols)):
            route = CD_PRECOMPUTE_AUTO
            put_aside = True
        else:
            cd_check_given_gram(ctx, x, n_rows, n_cols, given_gram.value())

    var ri = init_shuffle(n_cols)

    # cd.cuh:168-169, in math_t = float, left to right. Each factor in its
    # own local so no codegen may contract `(1 - l1_ratio) * alpha` into an
    # fma across the statement; the values are on the card regardless.
    var one_minus = Float32(1.0) - l1_ratio
    var l2_a = one_minus * alpha
    var l2_alpha = l2_a * Float32(n_rows)
    var l1_a = l1_ratio * alpha
    var l1_alpha = l1_a * Float32(n_rows)
    # Row 39 / DEVIATION 613: finite * [0,1] * n_rows -- finite or +inf,
    # never NaN, so these two host scalars are recorded raw.
    trace.record_scalar_f32(prefix + ".l1_alpha", l1_alpha)
    trace.record_scalar_f32(prefix + ".l2_alpha", l2_alpha)
    # lane w643: the soft-threshold's negative-branch floor, once per fit (-l1_alpha: the default fit's very words)
    var l1_floor = cd_l1_floor(l1_alpha, positive)
    # lane w689 (selection='random'): the seed's low 32 bits as the Gram kernels' argument, once per fit
    var seed_word = cd_seed_word(seed)

    # Precompute: colNorm, + l2_alpha, residual = labels.
    # (row_major: the Gram sweeps take the diagonal of the Gram instead)
    if not row_major:
        col_norm_l2_squared(ctx, squared, x, n_cols, n_rows, ws_rows, held_dots, launch.dot_plan)
        record_device_canon(ctx, trace, prefix + ".colnorm", squared, n_cols, canon_ws)
        ctx.enqueue_function[add_scalar_cols_kernel](
            squared.unsafe_ptr(), Int32(n_cols), l2_alpha,
            grid_dim=((n_cols + 255) // 256, 1, 1), block_dim=(256, 1, 1),
        )
        record_device_canon(ctx, trace, prefix + ".squared", squared, n_cols, canon_ws)
    ctx.enqueue_copy(dst_buf=residual, src_buf=labels)

    var conv = ctx.enqueue_create_buffer[DType.float32](3)
    var h_conv = ctx.enqueue_create_host_buffer[DType.float32](3)

    var n_iter = 0
    var device_sweeps = True
    # lane/apple-fast-linear: the intercept of the row-major form, from the
    # means read back with the Gram (set inside the Gram arm below)
    var rm_intercept = 0.0
    # scikit-learn's stopping rule (lane w520-s1a, `cd_sweep_candidate`): the duality gap of the last check and the
    # sweep it was taken at (-1: none yet); ||y||^2 of the centered labels, formed at the first check (`yy < 0`)
    var gap = 0.0
    var gap_at = -1
    var yy = -1.0
    comptime if CD_FAST_GRAM:
        # the grid kernels and their sizes: fast-only module, named in this branch only
        from solver.impl.cd_fast import CD_GG_CH, CD_GG_TPB, CD_GG_TS
        from solver.impl.cd_fast import cd_grid_gram_kernel, cd_grid_gram_red_kernel, cd_grid_means_kernel, cd_grid_sums_kernel
        # lane w643a: precompute=False (scikit-learn: never the Gram matrix) keeps the row sweeps; one Int compare
        # per fit, in this fast-only branch (IDENTICAL builds compile none of it)
        if (
            not trace.enabled
            and not want_residual
            and precompute != CD_PRECOMPUTE_FALSE
            and n_cols <= CD_GRAM_MAX_COLS
            and n_rows >= 4 * n_cols
        ):
            device_sweeps = False
            var p = n_cols
            var p1 = p + 1
            var gsum = List[Float64](capacity=p1 * p1)
            for _ in range(p1 * p1):
                gsum.append(0.0)
            var gmu = List[Float64](capacity=p1)
            # lane/apple-fast-linear: the product on the grid (see
            # cd_grid_gram_kernel's banner); row_major also takes the
            # means from the chunks and centers the tiles at them
            var nch = (n_rows + CD_GG_CH - 1) // CD_GG_CH
            var nt = (p1 + CD_GG_TS - 1) // CD_GG_TS
            var npairs = nt * (nt + 1) // 2
            var rm = Int32(1) if row_major else Int32(0)
            var dps = ctx.enqueue_create_buffer[DType.float32](nch * p1)
            var dmu = ctx.enqueue_create_buffer[DType.float32](p1)
            var dpg = ctx.enqueue_create_buffer[DType.float32](
                nch * npairs * CD_GG_TS * CD_GG_TS
            )
            var dgram = ctx.enqueue_create_buffer[DType.float32](p1 * p1)
            var hgram = ctx.enqueue_create_host_buffer[DType.float32](p1 * p1)
            var hmu = ctx.enqueue_create_host_buffer[DType.float32](p1)
            if row_major and fit_intercept:
                ctx.enqueue_function[cd_grid_sums_kernel](
                    x.unsafe_ptr(), labels.unsafe_ptr(), dps.unsafe_ptr(),
                    Int32(p), Int32(n_rows), rm,
                    grid_dim=(nch, 1, 1), block_dim=(CD_GG_TPB, 1, 1),
                )
                ctx.enqueue_function[cd_grid_means_kernel](
                    dps.unsafe_ptr(), dmu.unsafe_ptr(), Int32(p1), Int32(nch),
                    Int32(n_rows),
                    grid_dim=((p1 + CD_GG_TPB - 1) // CD_GG_TPB, 1, 1),
                    block_dim=(CD_GG_TPB, 1, 1),
                )
            else:
                # the columns are centered already (pre_process_data),
                # or there is no intercept to center for
                ctx.enqueue_memset(dmu, Float32(0.0))
            ctx.enqueue_function[cd_grid_gram_kernel](
                x.unsafe_ptr(), labels.unsafe_ptr(), dmu.unsafe_ptr(),
                dpg.unsafe_ptr(), Int32(p), Int32(n_rows), rm, Int32(npairs),
                Int32(nt),
                grid_dim=(nch * npairs, 1, 1), block_dim=(CD_GG_TPB, 1, 1),
            )
            ctx.enqueue_function[cd_grid_gram_red_kernel](
                dpg.unsafe_ptr(), dgram.unsafe_ptr(), Int32(p1), Int32(nch),
                Int32(npairs), Int32(nt),
                grid_dim=(
                    (npairs * CD_GG_TS * CD_GG_TS + CD_GG_TPB - 1) // CD_GG_TPB, 1, 1
                ),
                block_dim=(CD_GG_TPB, 1, 1),
            )
            ctx.enqueue_copy(dst_buf=hgram, src_buf=dgram)
            ctx.enqueue_copy(dst_buf=hmu, src_buf=dmu)
            ctx.synchronize()
            for q in range(p1 * p1):
                gsum[q] = Float64(hgram.unsafe_ptr().unsafe_load(q))
            for q in range(p1):
                gmu.append(Float64(hmu.unsafe_ptr().unsafe_load(q)))
            _ = dps^
            _ = dmu^
            _ = dpg^
            _ = dgram^
            _ = hgram^
            _ = hmu^
            var G = List[Float64](capacity=p * p)
            var c = List[Float64](capacity=p)
            for a in range(p):
                for b in range(p):
                    G.append(gsum[a * p1 + b])
                c.append(gsum[a * p1 + p])
            var w = List[Float64](capacity=p)
            var sq = List[Float64](capacity=p)
            for j in range(p):
                w.append(0.0)
                sq.append(G[j * p + j] + Float64(l2_alpha))
            var l1 = Float64(l1_alpha)
            # lane w643: the negative branch's floor (-l1, or below every finite float64 under positive), once per fit
            var l1_lo = -1.7976931348623157e308 if positive else -l1
            var tol64 = Float64(tol)
            # scikit-learn's stopping rule (lane w520-s1a): c stays X^T r = q - G w; q0 = X^T y and ||y||^2 are the
            # Gram's last column and corner (the centered [X | y] moments), so a check reads no row
            var q0 = c.copy()
            var yy_g = gsum[p * p1 + p]
            if warm:
                # lane w659 (warm_start=True): w starts at the caller's coefficients (one download of p words) and
                # c = X^T y - G w, the invariant the sweeps keep (c = X^T r), set once by the sweep's own update
                # statement per nonzero coefficient; a cold fit keeps w = 0, c = q0
                var hw0 = ctx.enqueue_create_host_buffer[DType.float32](p)
                ctx.enqueue_copy(dst_ptr=hw0.unsafe_ptr(), src_buf=coef)
                ctx.synchronize()
                for j in range(p):
                    w[j] = Float64(hw0.unsafe_ptr().unsafe_load(j))
                for j in range(p):
                    if w[j] != 0.0:
                        for k in range(p):
                            c[k] -= G[k * p + j] * w[j]
                _ = hw0^
            # lane w659a: scikit-learn 1.9.1 enet_coordinate_descent_gram checks the start's gap before its first
            # sweep (`if 0 <= gap <= tol: return ..., 0`); a warm fit only: a converged start runs no sweep
            var sweep_cap = epochs
            if warm:
                var wq0 = 0.0
                var wc0 = 0.0
                for j in range(p):
                    wq0 = wq0 + identical_mul64(w[j], q0[j])
                    wc0 = wc0 + identical_mul64(w[j], c[j])
                gap = cd_gap_value(c, w, yy_g - wq0 - wc0, yy_g - wq0, l1, Float64(l2_alpha), positive)
                gap_at = n_iter
                if gap >= 0.0 and gap <= identical_mul64(tol64, yy_g):
                    sweep_cap = 0
            while n_iter < sweep_cap:
                var coef_max = 0.0
                var diff_max = 0.0
                if shuffle:
                    # lane w689 (selection='random'): this epoch's p draws into the order list, once per epoch of a
                    # random fit (the device's draw, solver/impl/cd_selection.mojo)
                    cd_fill_random_order(ri, seed, 0, n_iter, p)
                for jj in range(p):
                    var j = ri[jj]
                    var old = w[j]
                    var rho = c[j] + G[j * p + j] * old
                    var r = 0.0
                    if rho > l1:
                        r = rho - l1
                    elif rho < l1_lo:
                        r = rho + l1
                    if sq[j] > Float64(CD_SQUARED_GUARD):
                        r = r / sq[j]
                    else:
                        r = 0.0
                    var dw = r - old
                    if dw != 0.0:
                        for k in range(p):
                            c[k] -= G[k * p + j] * dw
                    w[j] = r
                    if abs(dw) > diff_max:
                        diff_max = abs(dw)
                    if abs(r) > coef_max:
                        coef_max = abs(r)
                n_iter += 1
                if coef_max == 0.0 or (diff_max / coef_max) <= tol64 or n_iter == epochs:
                    # a candidate sweep (scikit-learn's): the gap of r = y - X w from the Gram words, float64
                    var wq = 0.0
                    var wc = 0.0
                    for j in range(p):
                        wq = wq + identical_mul64(w[j], q0[j])  # pinned product, then the add (row 9)
                        wc = wc + identical_mul64(w[j], c[j])
                    gap = cd_gap_value(c, w, yy_g - wq - wc, yy_g - wq, l1, Float64(l2_alpha), positive)
                    gap_at = n_iter
                    if gap < identical_mul64(tol64, yy_g):
                        break
            var hw = ctx.enqueue_create_host_buffer[DType.float32](p)
            for j in range(p):
                hw.unsafe_ptr().unsafe_store(j, Float32(w[j]))
            ctx.enqueue_copy(dst_buf=coef, src_buf=hw)
            ctx.synchronize()
            _ = hw^
            if row_major and fit_intercept and len(gmu) == p1:
                # postProcessData's intercept, mu_labels - mu_input . coef,
                # from the means the Gram pass read back
                var bb = gmu[p]
                for j in range(p):
                    bb -= gmu[j] * w[j]
                rm_intercept = bb
            _ = gmu^
    # lane/fam-linear: the IDENTICAL Gram sweeps (see CD_IDN_GRAM above); a
    # traced fit and a fit that wants the residual keep the row sweeps.
    comptime if CD_IDN_GRAM:
        if (
            not trace.enabled
            and not want_residual
            and not row_major
            and cd_idn_gram_shape(n_rows, n_cols, route)
        ):
            device_sweeps = False
            var gp = n_cols
            var gram = ctx.enqueue_create_buffer[DType.float32](gp * gp)
            var gq = ctx.enqueue_create_buffer[DType.float32](gp)
            var gst = ctx.enqueue_create_buffer[DType.float32](4)
            var h_gst = ctx.enqueue_create_host_buffer[DType.float32](4)
            var gws_a = identical_gemm_workspace_max_floats(gp, gp, n_rows)
            var gws_b = identical_gemm_workspace_max_floats(gp, 1, n_rows)
            var gws_n = gws_a if gws_a > gws_b else gws_b
            if gws_n < 1:
                gws_n = 1
            var gws = ctx.enqueue_create_buffer[DType.float32](gws_n)
            var x_b = x.create_sub_buffer[DType.float32](0, gp * n_rows)
            # X is column-major n_rows x n_cols: its columns are the rows of
            # an n_cols x n_rows NT operand. G = X^T X, q = X^T y.
            if route == CD_PRECOMPUTE_GIVEN:
                # lane w732: the caller's matrix is G, and its diagonal the sweeps' denominators (scikit-learn 1.9.1
                # `_cd_fast.pyx` enet_coordinate_descent_gram reads Q[ii, ii], never X's column norms)
                ref words = given_gram.value()
                var diagonal = List[Float32](capacity=gp)
                for j in range(gp):  # small-loop(the columns: one word each of the caller's matrix)
                    diagonal.append(ftz(words[j * gp + j] + l2_alpha))
                ctx.enqueue_copy(dst_buf=gram, src_ptr=words.unsafe_ptr())
                ctx.enqueue_copy(dst_buf=squared, src_ptr=diagonal.unsafe_ptr())
                ctx.synchronize()
                _ = len(diagonal)  # read through its address by the copy above
            else:
                identical_gemm_into(ctx, gram, x, x_b, gws, gp, gp, n_rows, OP_NT)
            identical_gemm_into(ctx, gq, x, labels, gws, gp, 1, n_rows, OP_NT)
            ctx.enqueue_memset(gst, Float32(0.0))
            # scikit-learn's stopping rule (lane w520-s1a): q0 = X^T y kept beside the kernel's q (= X^T r after each
            # launch), ||y||^2 once (the profile GEMM's 1 x 1 cell)
            var gq0 = ctx.enqueue_create_buffer[DType.float32](gp)
            ctx.enqueue_copy(dst_buf=gq0, src_buf=gq)
            if warm and route == CD_PRECOMPUTE_GIVEN:
                # lane w732: scikit-learn's start under a given matrix, q = X^T y - Q w: the same body over the matrix
                # (symmetric, so its rows are its columns) and q in place of the design and the residual
                cd_warm_residual(ctx, gram, gp, gp, coef, gq)
            elif warm:
                # lane w659 (warm_start=True): the kernel's q is X^T r of the coefficients it starts from, so a
                # warm fit sets r = y - X w up once (`cd_warm_residual`) and q = X^T r by the same profile GEMM as
                # q0 (the host column's `_col_dot` cells); q0 stays X^T y for the gap. A cold fit keeps q = q0.
                cd_warm_residual(ctx, x, n_rows, n_cols, coef, residual)
                identical_gemm_into(ctx, gq, x, residual, gws, gp, 1, n_rows, OP_NT)
            yy = cd_label_norm2(ctx, labels, n_rows)
            var tol_s = identical_mul64(Float64(tol), yy)
            # lane w659a: scikit-learn 1.9.1 enet_coordinate_descent_gram checks the start's gap before its first
            # sweep (`if 0 <= gap <= tol: return ..., 0`); a warm fit only: a converged start runs no sweep (n_iter_
            # 0). A cold fit compares n_iter with sweep_cap = epochs, the same compare as before
            var sweep_cap = epochs
            if warm:
                gap = cd_gap_gram(ctx, gq, gq0, coef, gp, yy, l1_alpha, l2_alpha, positive)
                gap_at = n_iter
                if gap >= 0.0 and gap <= tol_s:
                    sweep_cap = 0
            # TOMBSTONE: MOJOLEARN_IDN_CD_GRAM_EPOCHS_64 (DROPPED-slower) deleted 2026-10-10 by lane/postmerge-act-6; code recoverable at 9f83ea479.
            # Tried: C2's 64 epochs a launch at n_cols <= 64.
            # Restore: git apply experiments/removed/MOJOLEARN_IDN_CD_GRAM_EPOCHS_64.patch; record in docs/TOMBSTONES.md.
            # lane w742: past a block's columns an epoch is p coordinates over p // CD_IDN_GRAM_TPB cells a thread, so
            # the epochs a launch holds fall as the square of the columns: one launch keeps the work of a full narrow
            # one and never holds the device for minutes (the epoch count of a launch decides no bit)
            var per_launch = CD_IDN_GRAM_EPOCHS
            if gp > CD_IDN_GRAM_TPB:
                per_launch = max(1, CD_IDN_GRAM_EPOCHS * CD_IDN_GRAM_TPB * CD_IDN_GRAM_TPB // (gp * gp))
            # lane n2-cd-qn-glm-loops: CD_IDN_GRAM_POLL launches between host
            # reads (a converged launch returns at entry), one read per
            # CD_IDN_GRAM_POLL * CD_IDN_GRAM_EPOCHS epochs instead of one per
            # CD_IDN_GRAM_EPOCHS. Same epochs, same words, same n_iter.
            var queued = n_iter
            while n_iter < sweep_cap:
                var launches = 0
                while launches < CD_IDN_GRAM_POLL and queued < epochs:  # driver-loop: over launches of CD_IDN_GRAM_EPOCHS epochs; the device freezes at convergence
                    var e_here = epochs - queued
                    if e_here > per_launch:
                        e_here = per_launch
                    if shuffle:
                        # lane w689 (selection='random'): the drawing instantiation; one Bool per launch of
                        # CD_IDN_GRAM_EPOCHS epochs, the fit's own word
                        cd_idn_gram_launch[True](ctx, gram, gq, coef, squared, gst, gp, e_here, l1_alpha, l1_floor, tol,
                                                 seed_word)
                    else:
                        cd_idn_gram_launch[False](ctx, gram, gq, coef, squared, gst, gp, e_here, l1_alpha, l1_floor,
                                                  tol, seed_word)
                    queued += e_here
                    launches += 1
                ctx.enqueue_copy(dst_ptr=h_gst.unsafe_ptr(), src_buf=gst)
                ctx.synchronize()
                n_iter = Int(bitcast[DType.uint32](h_gst.unsafe_ptr().unsafe_load(1)))
                if h_gst.unsafe_ptr().unsafe_load(0) != Float32(0.0):
                    # a candidate sweep: the gap decides; not converged, clear the flag and go on from it
                    gap = cd_gap_gram(ctx, gq, gq0, coef, gp, yy, l1_alpha, l2_alpha, positive)
                    gap_at = n_iter
                    if gap < tol_s:
                        break
                    h_gst.unsafe_ptr().unsafe_store(0, Float32(0.0))
                    ctx.enqueue_copy(dst_buf=gst, src_ptr=h_gst.unsafe_ptr())
                    queued = n_iter
                    continue
                # not converged: the device ran every queued epoch
                n_iter = queued
            if gap_at != n_iter:
                gap = cd_gap_gram(ctx, gq, gq0, coef, gp, yy, l1_alpha, l2_alpha, positive)  # the last sweep's (scikit-learn's)
                gap_at = n_iter
            _ = gq0^
            _ = x_b^
            _ = gws^
            _ = gram^
            _ = gq^
            _ = gst^
            _ = h_gst^
    # fast-kernels2 (2026-12-07): a `fast` library given several devices runs
    # the covariance form (cd_fast_multi_device_fit). One Bool test per fit
    # (the plan was read once at the entry); a one-device plan goes on to the
    # unchanged row sweeps below. A traced fit, a fit that wants the residual
    # and the row-major Apple form keep their one-device contracts and are
    # refused by name under a multi-device plan.
    comptime if GLOBAL_NUMERIC_MODE != NUMERIC_IDENTICAL:
        if device_sweeps and not plan.single():
            if trace.enabled or want_residual or row_major:
                raise Error(
                    "parallel solver: the fast multi-device coordinate descent"
                    " runs the covariance form, which carries no residual, no"
                    " stage trace and no row-major design; one device serves"
                    " those"
                )
            if precompute == CD_PRECOMPUTE_FALSE:
                # lane w643a: scikit-learn's precompute=False forbids the Gram matrix, and the covariance form is one
                raise Error(
                    "NotImplementedError: parallel solver: the fast multi-device coordinate descent runs the"
                    " covariance (Gram) form, which precompute=False forbids; pass precompute='auto' or True, or fit"
                    " on one device"
                )
            var mg = cd_fast_multi_device_fit(
                plan, ctx, x, n_rows, n_cols, labels, coef, squared, epochs,
                l1_alpha, tol, l2_alpha, positive, warm, shuffle, seed,
            )
            n_iter = mg[0]
            gap = mg[1]
            gap_at = n_iter
            device_sweeps = False
    if warm and device_sweeps:
        # lane w659 (warm_start=True): the row sweeps read the residual of the coefficients they start from; set up
        # once here, after the routes that read no residual were decided (the Gram sweeps set theirs up above)
        cd_warm_residual(ctx, x, n_rows, n_cols, coef, residual)
        # lane w659a: scikit-learn 1.9.1 `_cd_fast.pyx` enet_coordinate_descent checks the duality gap of the start
        # BEFORE its first sweep ("Check convergence before entering the main loop": `if gap <= tol: return ..., 0`),
        # so a warm refit of a converged fit runs no sweep and reports n_iter_ 0. A warm fit only (a cold fit's
        # scikit-learn check is its own; this route's cold words are unchanged): one gap of the start, then no sweep
        yy = cd_label_norm2(ctx, labels, n_rows)
        gap = cd_gap_rows(ctx, x, residual, labels, coef, n_rows, n_cols, l1_alpha, l2_alpha, positive)
        gap_at = n_iter
        if gap <= identical_mul64(Float64(tol), yy):
            device_sweeps = False
    # lane/linear-apple2: the three-launch coordinate (see
    # cd_axpy_pair_kernel) where the profile dot is PLAN_SPLITK on one device.
    var three = False
    var part = contract_partition(n_rows)
    comptime if CD_THREE_LAUNCH:
        # `plan.single()` is the old `dc == "" or dc == "1"` test on
        # MOJOLEARN_SOLVER_DEVICE_COUNT, by definition: same gate, same bits.
        three = (
            launch.dot_plan < 0
            and plan.single()
            and part[1] > 0
            and choose_gemm_plan(1, 1, n_rows) == PLAN_SPLITK
        )
    var two = False
    comptime if CD_TWO_STEP:
        two = three
    # lane/gap-nv-classical2: the one-launch coordinate off Apple
    var fused = False
    comptime if CD_FUSED:
        fused = (
            launch.dot_plan < 0
            and plan.single()
            and part[1] > 0
            and part[1] <= CONTRACT_MAX_LEAVES
        )
        if fused:
            two = True
    if shuffle:
        # lane w689 (selection='random', draws with replacement): the fused and two-step forms read each coordinate
        # from the epoch's start buffer and write the other, which is the coordinate descent only when every
        # coordinate is visited once per epoch; a random fit takes the in-place forms (three-launch where its
        # profile dot is split, else one coordinate at a time). One Bool test per fit.
        two = False
        fused = False
    var ws_b = ctx.enqueue_create_buffer[DType.float32](part[1] if fused and part[1] > 0 else 1)
    var ws_in_a = True  # the next fold reads ws_rows (else ws_b)
    var fused_blocks = (part[1] + CD_FUSED_LEAVES - 1) // CD_FUSED_LEAVES
    var coef_b = ctx.enqueue_create_buffer[DType.float32](n_cols if two else 1)
    var conv_b = ctx.enqueue_create_buffer[DType.float32](3)
    var in_a = True  # coef_in is `coef` (else coef_b)
    var step_blocks = min(CD_STEP_MAX_BLOCKS, (n_rows + CD_STEP_TPB - 1) // CD_STEP_TPB)
    # lane n2-cd-qn-glm-loops: the stop test runs on the device at each
    # sweep's end (`cd_sweep_end_kernel` into `cst`), and the step kernels of
    # a sweep queued after it return at entry, so the fused NVIDIA / AMD path
    # reads `cst` once per CD_ROW_POLL sweeps instead of syncing every sweep.
    # The same sweeps run on the same words and the fit stops at the same
    # sweep: no bit moves. A traced fit (its records are per sweep) and the
    # Apple two-step path (its leaf launches are not gated) read every sweep.
    var cst = ctx.enqueue_create_buffer[DType.float32](4)
    var h_cst = ctx.enqueue_create_host_buffer[DType.float32](4)
    ctx.enqueue_memset(cst, Float32(0.0))
    var row_poll = 1
    if fused and not trace.enabled:
        row_poll = CD_ROW_POLL
    var two_start = n_iter
    var two_queued = n_iter
    if two:
        ctx.enqueue_copy(dst_buf=coef_b, src_buf=coef)
    while device_sweeps and two and n_iter < epochs:
        var in_chunk = 0
        while in_chunk < row_poll and two_queued < epochs:  # driver-loop: over sweeps queued between reads of the device stop word
            var pa = coef.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var pb = coef_b.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var cin = pa if in_a else pb
            var cout = pb if in_a else pa
            var vin = conv.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var vout = conv_b.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var stop_p = cst.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            ctx.enqueue_memset(conv, Float32(0.0))
            for j in range(n_cols + 1):  # driver-loop: over coordinates, each depends on the previous update
                var ci = ri[j] if j < n_cols else -1
                var prev = ri[j - 1] if j > 0 else -1
                if fused:
                    var wa = ws_rows.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
                    var wb = ws_b.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
                    var w_in = wa if ws_in_a else wb
                    var w_out = wb if ws_in_a else wa
                    ctx.enqueue_function[cd_fused_step_kernel](
                        residual.unsafe_ptr(), x.unsafe_ptr(), w_in, w_out,
                        cin, cout, squared.unsafe_ptr(), vin, vout,
                        Int32(prev), Int32(ci), Int32(n_rows), Int32(part[0]),
                        Int32(part[1]), l1_alpha, l1_floor, stop_p,
                        grid_dim=(fused_blocks, 1, 1), block_dim=(CD_FUSED_TPB, 1, 1),
                    )
                    if ci >= 0:
                        ws_in_a = not ws_in_a
                else:
                    ctx.enqueue_function[cd_step_kernel](
                        residual.unsafe_ptr(), x.unsafe_ptr(), ws_rows.unsafe_ptr(),
                        cin, cout, squared.unsafe_ptr(), vin, vout,
                        Int32(prev), Int32(ci), Int32(n_rows), Int32(part[1]), l1_alpha,
                        l1_floor, stop_p,
                        grid_dim=(step_blocks, 1, 1), block_dim=(CD_STEP_TPB, 1, 1),
                    )
                if prev >= 0:
                    var t = vin
                    vin = vout
                    vout = t
                if ci >= 0 and not fused:
                    ctx.enqueue_function[identical_gemm_leaf_kernel](
                        ws_rows.unsafe_ptr(), x.unsafe_ptr() + ci * n_rows,
                        residual.unsafe_ptr(),
                        Int32(1), Int32(1), Int32(n_rows), Int32(part[0]), Int32(part[1]),
                        Int32(n_rows), Int32(1), Int32(1), Int32(n_rows), Int32(part[1]),
                        grid_dim=((part[1] + SPLITK_LEAF_LAUNCH_TPB - 1) // SPLITK_LEAF_LAUNCH_TPB, 1, 1),
                        block_dim=(SPLITK_LEAF_LAUNCH_TPB, 1, 1),
                    )
            # the last update's maxima are in `vin`: into `conv`, the count
            # and the stop test into `cst` (this replaced the host copy of
            # conv_b into conv and the host test)
            ctx.enqueue_function[cd_sweep_end_kernel](
                conv.unsafe_ptr(), vin, cst.unsafe_ptr(), tol,
                grid_dim=(1, 1, 1), block_dim=(1, 1, 1),
            )
            in_a = not in_a
            two_queued += 1
            in_chunk += 1
        ctx.enqueue_copy(dst_ptr=h_cst.unsafe_ptr(), src_buf=cst)
        ctx.synchronize()
        n_iter = two_start + Int(bitcast[DType.uint32](h_cst.unsafe_ptr().unsafe_load(1)))
        var stopped = h_cst.unsafe_ptr().unsafe_load(0) != Float32(0.0)
        # the buffer holding the newest coefficients, from the sweeps the
        # device ran (a sweep after the stop flips nothing)
        in_a = (n_iter - two_start) % 2 == 0
        if trace.enabled:
            # row_poll == 1: one sweep since the last read
            var tag = prefix + ".sweep" + _pad3(n_iter - 1)
            if in_a:
                record_device_canon(ctx, trace, tag + ".coef", coef, n_cols, canon_ws)
            else:
                record_device_canon(ctx, trace, tag + ".coef", coef_b, n_cols, canon_ws)
            record_device_canon(ctx, trace, tag + ".resid", residual, n_rows, canon_ws)
            record_device_canon(ctx, trace, tag + ".conv", conv, 3, canon_ws)
        if stopped or (n_iter >= epochs and gap_at != n_iter):
            # a candidate sweep (or the last): scikit-learn's duality gap decides (`cd_gap_rows`, the newest
            # coefficients' buffer); not converged, clear the device flag and queue on from this sweep
            if yy < 0.0:
                yy = cd_label_norm2(ctx, labels, n_rows)
            if in_a:
                gap = cd_gap_rows(ctx, x, residual, labels, coef, n_rows, n_cols, l1_alpha, l2_alpha, positive)
            else:
                gap = cd_gap_rows(ctx, x, residual, labels, coef_b, n_rows, n_cols, l1_alpha, l2_alpha, positive)
            gap_at = n_iter
            if gap < identical_mul64(Float64(tol), yy):
                break
            if stopped:
                h_cst.unsafe_ptr().unsafe_store(0, Float32(0.0))
                ctx.enqueue_copy(dst_buf=cst, src_ptr=h_cst.unsafe_ptr())
                two_queued = n_iter
    _ = h_cst^
    _ = cst^
    if two and not in_a:
        ctx.enqueue_copy(dst_buf=coef, src_buf=coef_b)
    while device_sweeps and three and not two and n_iter < epochs:
        if shuffle:
            # lane w689 (selection='random'): this epoch's n_cols draws, once per epoch of a random fit
            cd_fill_random_order(ri, seed, 0, n_iter, n_cols)
        ctx.enqueue_memset(conv, Float32(0.0))
        for j in range(n_cols):  # driver-loop: over coordinates (features), each depends on the previous update
            var ci = ri[j]
            var prev = ri[j - 1] if j > 0 else -1
            ctx.enqueue_function[cd_axpy_pair_kernel](
                residual.unsafe_ptr(), x.unsafe_ptr(), coef.unsafe_ptr(),
                conv.unsafe_ptr(), Int32(ci), Int32(prev), Int32(n_rows),
                grid_dim=((n_rows + AXPY_TPB - 1) // AXPY_TPB, 1, 1),
                block_dim=(AXPY_TPB, 1, 1),
            )
            ctx.enqueue_function[identical_gemm_leaf_kernel](
                ws_rows.unsafe_ptr(), x.unsafe_ptr() + ci * n_rows,
                residual.unsafe_ptr(),
                Int32(1), Int32(1), Int32(n_rows), Int32(part[0]), Int32(part[1]),
                Int32(n_rows), Int32(1), Int32(1), Int32(n_rows), Int32(part[1]),
                grid_dim=((part[1] + SPLITK_LEAF_LAUNCH_TPB - 1) // SPLITK_LEAF_LAUNCH_TPB, 1, 1),
                block_dim=(SPLITK_LEAF_LAUNCH_TPB, 1, 1),
            )
            ctx.enqueue_function[cd_fold_update_kernel](
                coef.unsafe_ptr(), ws_rows.unsafe_ptr(), squared.unsafe_ptr(),
                conv.unsafe_ptr(), Int32(ci), Int32(part[1]), l1_alpha, l1_floor,
                grid_dim=(1, 1, 1), block_dim=(SPLITK_FOLD_TPB, 1, 1),
            )
        # the last coordinate's closing axpy: residual += conv.coef * X[:, ci]
        axpy_device_alpha(
            ctx, residual, x, ri[n_cols - 1] * n_rows, conv, 0, n_rows,
            launch.axpy_tpb, launch.axpy_two_d_grid,
        )
        ctx.enqueue_copy(dst_ptr=h_conv.unsafe_ptr(), src_buf=conv)
        ctx.synchronize()
        var coef_max = h_conv.unsafe_ptr().unsafe_load(1)
        var diff_max = h_conv.unsafe_ptr().unsafe_load(2)
        n_iter += 1
        var tag = prefix + ".sweep" + _pad3(n_iter - 1)
        record_device_canon(ctx, trace, tag + ".coef", coef, n_cols, canon_ws)
        record_device_canon(ctx, trace, tag + ".resid", residual, n_rows, canon_ws)
        record_device_canon(ctx, trace, tag + ".conv", conv, 3, canon_ws)
        if cd_sweep_candidate(coef_max, diff_max, tol) or n_iter == epochs:
            # a candidate sweep (or the last): scikit-learn's duality gap decides (lane w520-s1a)
            if yy < 0.0:
                yy = cd_label_norm2(ctx, labels, n_rows)
            gap = cd_gap_rows(ctx, x, residual, labels, coef, n_rows, n_cols, l1_alpha, l2_alpha, positive)
            gap_at = n_iter
            if gap < identical_mul64(Float64(tol), yy):
                break
    while device_sweeps and not three and not two and n_iter < epochs:
        # a cyclic fit keeps ri the identity; a random one (lane w689) draws this epoch's n_cols coordinates into it,
        # once per epoch
        if shuffle:
            cd_fill_random_order(ri, seed, 0, n_iter, n_cols)
        ctx.enqueue_memset(conv, Float32(0.0))
        for j in range(n_cols):  # driver-loop: over coordinates (features), each depends on the previous update
            var ci = ri[j]
            # remember current coef
            ctx.enqueue_function[cd_remember_coef_kernel](
                conv.unsafe_ptr(), coef.unsafe_ptr(), Int32(ci),
                grid_dim=(1, 1, 1), block_dim=(1, 1, 1),
            )
            # residual[:] += coef[ci] * X[:, ci]
            axpy_device_alpha(
                ctx, residual, x, ci * n_rows, coef, ci, n_rows,
                launch.axpy_tpb, launch.axpy_two_d_grid,
            )
            # coef[ci] = dot(X[:, ci], residual[:])
            var x_col = x.create_sub_buffer[DType.float32](ci * n_rows, n_rows)
            var coef_ci = coef.create_sub_buffer[DType.float32](ci, 1)
            comptime if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL:
                profile_dot_into(
                    ctx, coef_ci, x_col, residual, ws_rows, n_rows, launch.dot_plan, held_dots
                )
            else:
                # raft::linalg::gemv<math_t, true>(false, 1, n_rows, ...):
                # cuBLAS, CLOSED; MAX's gemv is the mirror.
                gemv_n(ctx, coef_ci, x_col, residual, 1, n_rows)
            # SoftThreshold(dot, l1_alpha) / squared, and the criteria.
            ctx.enqueue_function[cd_update_coef_kernel](
                coef.unsafe_ptr(), Int32(ci), squared.unsafe_ptr(),
                conv.unsafe_ptr(), l1_alpha, l1_floor,
                grid_dim=(1, 1, 1), block_dim=(1, 1, 1),
            )
            # residual[:] += conv.coef * X[:, ci]   (conv.coef == -r)
            axpy_device_alpha(
                ctx, residual, x, ci * n_rows, conv, 0, n_rows,
                launch.axpy_tpb, launch.axpy_two_d_grid,
            )
            _ = x_col^
            _ = coef_ci^
        # update_host(&h_convState, convStateLoc, 1); sync
        ctx.enqueue_copy(dst_ptr=h_conv.unsafe_ptr(), src_buf=conv)
        ctx.synchronize()
        var coef_max = h_conv.unsafe_ptr().unsafe_load(1)
        var diff_max = h_conv.unsafe_ptr().unsafe_load(2)
        n_iter += 1
        var tag = prefix + ".sweep" + _pad3(n_iter - 1)
        record_device_canon(ctx, trace, tag + ".coef", coef, n_cols, canon_ws)
        record_device_canon(ctx, trace, tag + ".resid", residual, n_rows, canon_ws)
        record_device_canon(ctx, trace, tag + ".conv", conv, 3, canon_ws)
        if cd_sweep_candidate(coef_max, diff_max, tol) or n_iter == epochs:
            # a candidate sweep (or the last): scikit-learn's duality gap decides (lane w520-s1a)
            if yy < 0.0:
                yy = cd_label_norm2(ctx, labels, n_rows)
            gap = cd_gap_rows(ctx, x, residual, labels, coef, n_rows, n_cols, l1_alpha, l2_alpha, positive)
            gap_at = n_iter
            if gap < identical_mul64(Float64(tol), yy):
                break
    if device_sweeps and gap_at != n_iter:
        # no check ran at the last sweep (no sweep ran): its gap is still the fit's dual_gap_ (lane w520-s1a)
        if yy < 0.0:
            yy = cd_label_norm2(ctx, labels, n_rows)
        gap = cd_gap_rows(ctx, x, residual, labels, coef, n_rows, n_cols, l1_alpha, l2_alpha, positive)
        gap_at = n_iter

    var intercept = Float32(0.0)
    if fit_intercept and row_major:
        intercept = Float32(rm_intercept)
    elif fit_intercept:
        var d_intercept = ctx.enqueue_create_buffer[DType.float32](1)
        intercept = post_process_data(
            ctx, x, n_rows, n_cols, labels, coef, mu_input, mu_labels,
            d_intercept, ws_cols, held_dots, launch.dot_plan,
        )
        _ = d_intercept^
    ctx.synchronize()
    record_device_canon(ctx, trace, prefix + ".final.coef", coef, n_cols, canon_ws)
    record_scalar_f32_canon(trace, prefix + ".intercept", intercept)
    var iters = List[Int32]()
    iters.append(Int32(n_iter))
    trace.record_list_i32(prefix + ".n_iter", iters)

    if want_residual:
        ctx.enqueue_copy(dst_buf=residual_out, src_buf=residual)
        ctx.synchronize()

    # [[mojo-buffer-freed-at-last-use]]: every scratch outlives the queue.
    _ = residual^
    _ = squared^
    _ = mu_input^
    _ = mu_labels^
    _ = ws_rows^
    _ = ws_cols^
    _ = ones^
    _ = conv^
    _ = conv_b^
    _ = coef_b^
    _ = ws_b^
    _ = h_conv^
    _ = canon_ws^
    _ = held_dots^
    # (n_iter, intercept, the duality gap of the last check: the Gram form's, n_rows times scikit-learn's dual_gap_)
    return (n_iter, intercept, gap, put_aside)


def _pad3(i: Int) -> String:
    var s = String(i)
    while s.byte_length() < 3:
        s = String("0") + s
    return s


def cd_predict(
    ctx: DeviceContext,
    mut x: DeviceBuffer[DType.float32],
    n_rows: Int,
    n_cols: Int,
    mut coef: DeviceBuffer[DType.float32],
    intercept: Float32,
    mut preds: DeviceBuffer[DType.float32],
    loss: Int,
) raises:
    """`cdPredict`, `cd.cuh:293-307`: the guards, then `linearRegH`."""
    if n_cols <= 0:
        raise Error(
            "Parameter n_cols: number of columns cannot be less than one"
        )
    # A prediction takes any row count >= 1 (scikit-learn predicts one
    # row); cuML's two-row floor belongs to the fit (cdFit), not cdPredict.
    if loss != LOSS_SQRD_LOSS:
        raise Error(
            "Parameter loss: Only SQRT_LOSS function is supported for now"
            " (got " + loss_funct_name(loss) + ")"
        )
    linear_reg_h(ctx, x, n_rows, n_cols, coef, preds, intercept)
