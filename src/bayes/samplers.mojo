# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The samplers of the Bayesian sampling family (lane nf-mcmc, 2026-12-01): random-walk Metropolis, Hamiltonian
Monte Carlo with a fixed number of leapfrog steps, and the No-U-Turn sampler, with Stan's windowed warmup (dual
averaging of the step size, a diagonal mass matrix from Welford variances). ONE body per operation: every body
here runs one chain, called by one device thread per chain (bayes/device.mojo) and by one host task per chain
(bayes/run.mojo). Many chains at once is the parallel axis; a chain is sequential by nature.

MORE TRANSITIONS OF THE SAME DRIVER (lane w1367, 2026-12-31): MALA (one leapfrog step of HMC), slice sampling along a
random direction, elliptical slice sampling, Gibbs sampling with a kernel a site, SGLD, SGHMC and parallel tempering.
`segment_body` is the one loop; its compile-time word GROUP (`algo_group`), chosen once per launch or host task, names
the transitions it can run, so a kernel holds its own group's code and no other's. The plan words only they read are
read in their groups alone (`own_read`): the kernel of NUTS, HMC and the random walk reads the words it always did.

THE WORDS these transitions draw are bayes/stream.mojo's BAYES_P_TRANSITION run: a transition's normals first, its
uniforms behind them (`word_unit`). NUTS, HMC (MALA with it) and the random walk keep a purpose a draw.

THE HAZARD ROWS (every decision a floating value makes, each on a pinned float32 word with its tie rule):
  H1 accept / reject (random-walk Metropolis, HMC): accept when u < a, u = unit(seed, chain, iteration, ACCEPT, 0)
     in [0, 1), a = 1 when the log ratio (or -dH) is >= 0, else exp(log ratio); a NaN ratio is a = 0 (reject).
     Tie u == a rejects. A tempered replica, an exchange of two and a random_walk site of a sweep: the same rule, u a
     word of the transition's run.
  H2 NUTS direction: forward (to the right) when unit(DIRECTION, depth) < 0.5, else backward.
  H3 NUTS leaf energy: dH = H(leaf) - H0 with a NaN H read as +inf; the leaf DIVERGES when dH > 1000 (Stan's and
     NumPyro's max delta energy); a divergent subtree is discarded and the tree stops.
  H4 NUTS U-turn: the span (left momentum rl, right momentum rr, momentum sum rho) persists only when
     (M^-1 rl) . rho > 0 AND (M^-1 rr) . rho > 0 (Stan's generalized criterion); a zero or NaN dot is a U-turn.
     Checked for every completed sub-subtree at each leaf (NumPyro's iterative checkpoints: idx_max =
     popcount(k >> 1), idx_min = idx_max - popcount((~k & (k + 1)) - 1) + 1, checked from idx_max down), and for
     the whole trajectory after each doubling. A subtree that turns inside is discarded (Hoffman and Gelman's
     s' = 0) and the tree stops.
  H5 NUTS multinomial selection inside a subtree (progressive, uniform): leaf k replaces the subtree's proposal
     when unit(SUBTREE, leapfrog count) < exp(w_k - lse(W_{k-1}, w_k)); the first leaf is taken; tie rejects.
  H6 NUTS selection between trees (progressive, biased): the new subtree's proposal is taken when its log weight
     is > the old tree's, else when unit(TOP, depth) < exp(w_new - w_old); tie rejects.
  H7 tree depth: at most `max_tree_depth` doublings (2^depth - 1 leapfrogs at most): an iteration bound, never a
     floating test.
  H8 step-size search (Stan's init_stepsize): direction +1 when H0 - H > log(0.8) on the first trial, else -1;
     the step doubles (halves) until the test flips, at most 50 trials; a step above 1e7 or equal to 0 stops the
     chain with status 2.
  H9 the HMC leapfrog count with num_steps None: L = ceil(trajectory_length / step_size) (float32 quotient, then
     the integer ceiling), at least 1, at most BAYES_MAX_HMC_STEPS.
  H12 a slice (slice and elliptical slice sampling): a point is inside when its log density is > the slice's height; a
     NaN and a tie are outside. At most `max_steps_out` widenings and BAYES_SLICE_SHRINKS shrinkages (iteration
     bounds); a chain whose interval is used up stays where it is and the draw reads diverging.
  H13 SGLD and SGHMC have no accept test: a move to a point that is not finite is not taken and reads diverging.
Every draw is read through bayes/stream.mojo. Every sum is in the order bayes/common.mojo states.

THE WORKSPACE of a chain is `stride` float32 words: NV vectors of d words (the BV_* indices below, then 2 D
checkpoint vectors), then BS_COUNT scalars (the BS_* indices). It lives in host memory (host column) or in one
device buffer (device column); the per-thread frame holds only scalars.

THE DENSE MASS MATRIX (dense_mass=True; PL_DENSE). The bodies that read the mass matrix take it as a compile-time
Bool `DENSE`, chosen once per launch or host task by the driver, so a diagonal run executes the statements it always
did and no loop asks which form it is in. A dense chain has 3 d^2 + d more words after its scalars (`dense_words`):
M^-1 (d x d, both triangles, row-major), its lower Cholesky factor L (M^-1 = L L^T), the window's co-moment sums
(lower triangle) and one scratch vector. A momentum is r = L^-T z, so its covariance is L^-T L^-1 = M (Stan's
dense_e_metric, NumPyro's dense_mass); the kinetic energy is 1/2 r . M^-1 r, the drift eps M^-1 r. The factor is the
tree's small Cholesky (pmx/words.mojo `pmx_cholesky`) and the solve its backward form (optimize/linalg_body.mojo
`opt_backward_solve`). M^-1 is symmetric, so both ends of a U-turn test share the one product M^-1 rho.

Module state: none.
"""
from std.memory import bitcast
from bayes.common import (
    F32P, I64P, add, sub, mul, div, ex, lg, sq, dot4, wdot4, fold4, copyv, zerov, pinf, ninf, finite,
)
from core.lse_line import lse_pair
from core.split_flow import SplitFlow, split_leapfrog
from optimize.linalg_body import opt_backward_solve
from pmx.words import pmx_cholesky
from bayes.stream import (
    bayes_unit, bayes_normal, BAYES_P_INIT_POS, BAYES_P_MOMENTUM, BAYES_P_DIRECTION, BAYES_P_SUBTREE, BAYES_P_TOP,
    BAYES_P_PROPOSAL, BAYES_P_ACCEPT, BAYES_P_STEP_SEARCH, BAYES_P_TRANSITION,
)
from bayes.models import (
    MODEL_GRAM, ModelPtr, ModelView, Minibatch, gram_view, model_batch_grad, model_conditional, model_logp_grad, model_ptr,
)
from checks.numerics import ftz, identical_cos, identical_sin
from pmx.words import pmx_forward_solve

comptime ALGO_RWM = 1
comptime ALGO_HMC = 2
comptime ALGO_NUTS = 3
#: (MALA runs ALGO_HMC's transition with one leapfrog step: bayes/bayes_member.mojo writes that plan, PL_LANGEVIN set)
comptime ALGO_MALA = 4
comptime ALGO_SLICE = 5
comptime ALGO_ELLIPTICAL = 6
comptime ALGO_GIBBS = 7
comptime ALGO_SGLD = 8
comptime ALGO_SGHMC = 9
comptime ALGO_TEMPERING = 10

#: the groups of transitions a kernel is compiled for (`algo_group`)
comptime GROUP_TRAJECTORY = 0
comptime GROUP_SLICE = 1
comptime GROUP_STOCHASTIC = 2
comptime GROUP_LADDER = 3
comptime GROUP_SWEEP = 4

#: the most shrinkages of one slice: each keeps the current point inside, and float32 has none left to make
comptime BAYES_SLICE_SHRINKS = 100
#: the stream words one coordinate of a Gibbs sweep owns: a normal's two, or a slice's 3 + BAYES_SLICE_SHRINKS
comptime BAYES_SWEEP_WORDS = 256
#: what moves a coordinate of a Gibbs sweep (the sampler's words: bayes/bayes_schema.mojo `bayes_site_kernels_hook`)
comptime SWEEP_CONJUGATE = 0
comptime SWEEP_SLICE = 1
comptime SWEEP_WALK = 2
#: (the place behind the last coordinate: no kernel)
comptime SWEEP_DONE = 3
comptime BAYES_TWO_PI = Float32(6.283185307179586)

comptime BAYES_MAX_DELTA_H = Float32(1000.0)
comptime BAYES_MAX_HMC_STEPS = 1024
comptime BAYES_INIT_ATTEMPTS = 100
comptime BAYES_STEP_TRIALS = 50
#: log(0.8), the step-size search's target (Stan init_stepsize)
comptime BAYES_LOG_08 = Float32(-0.2231435513142097)

comptime STATUS_OK = 0
comptime STATUS_NO_INIT = 1
comptime STATUS_STEP_SEARCH = 2
comptime STATUS_BAD_INIT = 3
comptime STATUS_DENSE_MASS = 4

#: the workspace vectors (d words each)
comptime BV_POS = 0
comptime BV_GRAD = 1
comptime BV_INVM = 2
comptime BV_SQRTM = 3
comptime BV_WMEAN = 4
comptime BV_WM2 = 5
comptime BV_R = 6
comptime BV_THL = 7
comptime BV_RL = 8
comptime BV_GL = 9
comptime BV_THR = 10
comptime BV_RR = 11
comptime BV_GR = 12
comptime BV_PROP = 13
comptime BV_PROPG = 14
comptime BV_SUBP = 15
comptime BV_SUBG = 16
comptime BV_RHO = 17
comptime BV_SRHO = 18
comptime BV_WTH = 19
comptime BV_WR = 20
comptime BV_WG = 21
comptime BV_CK = 22

#: the workspace scalars (after the vectors)
comptime BS_LOGP = 0
comptime BS_EPS = 1
comptime BS_MU = 2
comptime BS_SBAR = 3
comptime BS_XBAR = 4
comptime BS_DACOUNT = 5
comptime BS_WCOUNT = 6
comptime BS_STATUS = 7
comptime BS_LOGPL = 8
comptime BS_LOGPR = 9
comptime BS_PROPLOGP = 10
comptime BS_SUBLOGP = 11
comptime BS_WLOGP = 12
comptime BS_COUNT = 16

#: the plan words (Int64; a float option is its float32 bits)
comptime PL_ALGO = 0
comptime PL_KIND = 1
comptime PL_N = 2
comptime PL_P = 3
comptime PL_D = 4
comptime PL_INTERCEPT = 5
comptime PL_S0 = 6
comptime PL_S1 = 7
comptime PL_S2 = 8
comptime PL_CHAINS = 9
comptime PL_WARMUP = 10
comptime PL_SAMPLES = 11
comptime PL_THIN = 12
comptime PL_KEPT = 13
comptime PL_SEED_LO = 14
comptime PL_SEED_HI = 15
comptime PL_EPS0 = 16
comptime PL_ADAPT_STEP = 17
comptime PL_ADAPT_MASS = 18
comptime PL_TARGET = 19
comptime PL_DEPTH = 20
comptime PL_NSTEPS = 21
comptime PL_TRAJ = 22
comptime PL_SCALE = 23
comptime PL_HAS_INIT = 24
comptime PL_WIN_LO = 25
comptime PL_WIN_HI = 26
comptime PL_STRIDE = 27
comptime PL_DENSE = 28
#: THE WORDS BEHIND THE PLAN: read by the groups that use them (`own_read`) and by the driver, never by `plan_read`.
#: 1: the step leaves as MALA's step size, eps^2 / 2 (`final_body` LANGEVIN, which the driver chooses)
comptime PL_LANGEVIN = 29
#: the sampler's own constants behind the model's words in data buffer `a`: where they start and how many they are
#: (elliptical: mean (d), then the factor (d x d); Gibbs: a kernel (d), then the end of each coordinate's site (d);
#: tempering: the inverse temperatures (R), then the replicas' proposal scales (R), R the plan's nsteps)
comptime PL_AUX = 30
comptime PL_AUX_COUNT = 31
#: the most widenings of a slice
comptime PL_STEPS_OUT = 32
#: SGLD and SGHMC: the minibatch (0: every row), the schedule eps (offset + t)^-decay, the temperature, SGHMC's friction
#: and its noise estimate, and 1 when the run answers the potential energy
comptime PL_BATCH = 33
comptime PL_DECAY = 34
comptime PL_OFFSET = 35
comptime PL_TEMPERATURE = 36
comptime PL_ALPHA = 37
comptime PL_BETA = 38
comptime PL_ENERGY = 39
#: Gibbs: 1 when the target is a linear regression, whose sufficient statistics lie behind the sweep's constants
#: (bayes/gram.mojo)
comptime PL_GRAM = 40
comptime PL_COUNT = 41

#: the extra fields: float32 words (accept_prob, potential_energy) and int64 words (diverging, num_steps,
#: tree_depth), each a (chains, kept draws) block in this order
comptime EF_ACCEPT = 0
comptime EF_ENERGY = 1
comptime EF_COUNT = 2
comptime EI_DIVERGING = 0
comptime EI_STEPS = 1
comptime EI_DEPTH = 2
comptime EI_COUNT = 3

#: Stan's dual-averaging constants (gamma, t0, kappa)
comptime DA_GAMMA = Float32(0.05)
comptime DA_T0 = Float32(10.0)
comptime DA_KAPPA = Float32(0.75)


def workspace_vectors(depth: Int) -> Int:
    return BV_CK + 2 * depth


def dense_words(d: Int) -> Int:
    """The words a dense mass matrix adds to a chain's workspace: M^-1, its factor, the co-moments, one vector."""
    return 3 * d * d + d


def workspace_stride(d: Int, depth: Int, dense: Bool = False) -> Int:
    return workspace_vectors(depth) * d + BS_COUNT + (dense_words(d) if dense else 0)


def ladder_depth(d: Int, replicas: Int) -> Int:
    """The plan's depth for a tempering ladder: the 2 depth vectors from BV_CK hold the positions of the replicas after
    the first, which is the chain's own, and the log densities of all of them."""
    return (replicas - 1 + (replicas + d - 1) // d + 1) // 2


def algo_group(algo: Int) -> Int:
    """The group of transitions (GROUP_*) whose kernel runs `algo`."""
    if algo == ALGO_SLICE or algo == ALGO_ELLIPTICAL:
        return GROUP_SLICE
    if algo == ALGO_GIBBS:
        return GROUP_SWEEP
    if algo == ALGO_SGLD or algo == ALGO_SGHMC:
        return GROUP_STOCHASTIC
    return GROUP_LADDER if algo == ALGO_TEMPERING else GROUP_TRAJECTORY


@always_inline
def f32_of(word: Int64) -> Float32:
    return bitcast[DType.float32](UInt32(Int(word) & 0xFFFFFFFF))


@always_inline
def word_of(x: Float32) -> Int64:
    return Int64(Int(bitcast[DType.uint32](x)))


@fieldwise_init
struct Plan(ImplicitlyCopyable, Movable):
    """The plan words of a run, read once per thread or task (`plan_read`)."""
    var algo: Int
    var kind: Int
    var n: Int
    var p: Int
    var d: Int
    var intercept: Bool
    var s0: Float32
    var s1: Float32
    var s2: Float32
    var chains: Int
    var warmup: Int
    var samples: Int
    var thin: Int
    var kept: Int
    var seed_lo: UInt32
    var seed_hi: UInt32
    var eps0: Float32
    var adapt_step: Bool
    var adapt_mass: Bool
    var target: Float32
    var depth: Int
    var nsteps: Int
    var traj: Float32
    var scale: Float32
    var has_init: Bool
    var win_lo: Int
    var win_hi: Int
    var stride: Int
    var dense: Bool


@always_inline
def plan_read(w: I64P) -> Plan:
    return Plan(
        Int(w[unsafe_offset=PL_ALGO]), Int(w[unsafe_offset=PL_KIND]), Int(w[unsafe_offset=PL_N]), Int(w[unsafe_offset=PL_P]), Int(w[unsafe_offset=PL_D]), w[unsafe_offset=PL_INTERCEPT] != 0,
        f32_of(w[unsafe_offset=PL_S0]), f32_of(w[unsafe_offset=PL_S1]), f32_of(w[unsafe_offset=PL_S2]), Int(w[unsafe_offset=PL_CHAINS]), Int(w[unsafe_offset=PL_WARMUP]),
        Int(w[unsafe_offset=PL_SAMPLES]), Int(w[unsafe_offset=PL_THIN]), Int(w[unsafe_offset=PL_KEPT]), UInt32(Int(w[unsafe_offset=PL_SEED_LO]) & 0xFFFFFFFF),
        UInt32(Int(w[unsafe_offset=PL_SEED_HI]) & 0xFFFFFFFF), f32_of(w[unsafe_offset=PL_EPS0]), w[unsafe_offset=PL_ADAPT_STEP] != 0, w[unsafe_offset=PL_ADAPT_MASS] != 0,
        f32_of(w[unsafe_offset=PL_TARGET]), Int(w[unsafe_offset=PL_DEPTH]), Int(w[unsafe_offset=PL_NSTEPS]), f32_of(w[unsafe_offset=PL_TRAJ]), f32_of(w[unsafe_offset=PL_SCALE]),
        w[unsafe_offset=PL_HAS_INIT] != 0, Int(w[unsafe_offset=PL_WIN_LO]), Int(w[unsafe_offset=PL_WIN_HI]), Int(w[unsafe_offset=PL_STRIDE]),
        w[unsafe_offset=PL_DENSE] != 0,
    )


struct OwnWords(ImplicitlyCopyable, Movable):
    """The words behind the plan that a group's transitions read (`own_read`); 0 where the group reads none."""
    var aux: Int
    var steps_out: Int
    var gram: Int            # where the sufficient statistics start in data buffer `a` (0: none)
    var batch: Int
    var decay: Float32
    var offset: Float32
    var temperature: Float32
    var alpha: Float32
    var beta: Float32
    var energy: Bool

    @always_inline
    def __init__(out self):
        self.aux = 0
        self.steps_out = 0
        self.gram = 0
        self.batch = 0
        self.decay = Float32(0.0)
        self.offset = Float32(0.0)
        self.temperature = Float32(0.0)
        self.alpha = Float32(0.0)
        self.beta = Float32(0.0)
        self.energy = False


@always_inline
def own_read[GROUP: Int](w: I64P) -> OwnWords:
    """A group's own words, read once per thread or task beside `plan_read`. GROUP_TRAJECTORY reads none: its kernels hold
    no load, no branch and no register for the other samplers' words."""
    var own = OwnWords()
    comptime if GROUP == GROUP_SLICE or GROUP == GROUP_SWEEP or GROUP == GROUP_LADDER:
        own.aux = Int(w[unsafe_offset=PL_AUX])
    comptime if GROUP == GROUP_SLICE or GROUP == GROUP_SWEEP:
        own.steps_out = Int(w[unsafe_offset=PL_STEPS_OUT])
    comptime if GROUP == GROUP_SWEEP:
        if w[unsafe_offset=PL_GRAM] != 0:
            own.gram = own.aux + Int(w[unsafe_offset=PL_AUX_COUNT])
    comptime if GROUP == GROUP_STOCHASTIC:
        own.batch = Int(w[unsafe_offset=PL_BATCH])
        own.decay = f32_of(w[unsafe_offset=PL_DECAY])
        own.offset = f32_of(w[unsafe_offset=PL_OFFSET])
        own.temperature = f32_of(w[unsafe_offset=PL_TEMPERATURE])
        own.alpha = f32_of(w[unsafe_offset=PL_ALPHA])
        own.beta = f32_of(w[unsafe_offset=PL_BETA])
        own.energy = w[unsafe_offset=PL_ENERGY] != 0
    return own


@always_inline
def plan_model(pl: Plan, a: F32P, b: F32P) -> ModelView:
    """The model of a run over its two data buffers `a`, `b`: a kernel's pointer arguments on the device, the
    host buffers' pointers on the host (never a pointer rebuilt from an Int inside a kernel: bayes/models.mojo
    `ModelView`)."""
    return ModelView(pl.kind, model_ptr(a), model_ptr(b), pl.n, pl.p, pl.d, pl.intercept, pl.s0, pl.s1, pl.s2)


@fieldwise_init
struct Trans(ImplicitlyCopyable, Movable):
    """One transition's report: the acceptance statistic, the leapfrog count, divergence and the tree depth."""
    var accept: Float32
    var steps: Int
    var diverging: Bool
    var depth: Int


@always_inline
def _vec(ws: F32P, d: Int, which: Int) -> F32P:
    return ws.unsafe_offset(which * d)


@always_inline
def _sc(ws: F32P, nv: Int, d: Int) -> F32P:
    return ws.unsafe_offset(nv * d)


@always_inline
def mass_inv[DENSE: Bool](ws: F32P, d: Int, nv: Int) -> F32P:
    """The chain's inverse mass: its diagonal (d words), or the d x d matrix of a dense run."""
    comptime if DENSE:
        return ws.unsafe_offset(nv * d + BS_COUNT)
    else:
        return _vec(ws, d, BV_INVM)


@always_inline
def mass_root[DENSE: Bool](ws: F32P, d: Int, nv: Int) -> F32P:
    """What scales a momentum draw: sqrt(M)'s diagonal, or the Cholesky factor of a dense run's M^-1."""
    comptime if DENSE:
        return ws.unsafe_offset(nv * d + BS_COUNT + d * d)
    else:
        return _vec(ws, d, BV_SQRTM)


@always_inline
def mass_sums[DENSE: Bool](ws: F32P, d: Int, nv: Int) -> F32P:
    """The window's squared deviations (d words), or a dense run's co-moments (d x d, the lower triangle)."""
    comptime if DENSE:
        return ws.unsafe_offset(nv * d + BS_COUNT + 2 * d * d)
    else:
        return _vec(ws, d, BV_WM2)


@always_inline
def quad4(mat: F32P, a: F32P, b: F32P, d: Int) -> Float32:
    """sum_i (mat_i . a) b_i for the d x d matrix `mat`: each row's product by `dot4`, the rows in the same fold."""
    var p0 = Float32(0.0)
    var p1 = Float32(0.0)
    var p2 = Float32(0.0)
    var p3 = Float32(0.0)
    for i in range(d):
        var t = mul(dot4(mat.unsafe_offset(i * d), a, d), b[unsafe_offset=i])
        var lane = i - (i // 4) * 4
        if lane == 0:
            p0 = add(p0, t)
        elif lane == 1:
            p1 = add(p1, t)
        elif lane == 2:
            p2 = add(p2, t)
        else:
            p3 = add(p3, t)
    return fold4(p0, p1, p2, p3)


@always_inline
def both_positive_dense(mat: F32P, rho: F32P, ra: F32P, rb: F32P, d: Int) -> Bool:
    """H4 with a dense M^-1 (symmetric): w = M^-1 rho once, then w . ra > 0 and w . rb > 0 (`quad4`'s folds)."""
    var a0 = Float32(0.0)
    var a1 = Float32(0.0)
    var a2 = Float32(0.0)
    var a3 = Float32(0.0)
    var b0 = Float32(0.0)
    var b1 = Float32(0.0)
    var b2 = Float32(0.0)
    var b3 = Float32(0.0)
    for i in range(d):
        var w = dot4(mat.unsafe_offset(i * d), rho, d)
        var ta = mul(w, ra[unsafe_offset=i])
        var tb = mul(w, rb[unsafe_offset=i])
        var lane = i - (i // 4) * 4
        if lane == 0:
            a0 = add(a0, ta)
            b0 = add(b0, tb)
        elif lane == 1:
            a1 = add(a1, ta)
            b1 = add(b1, tb)
        elif lane == 2:
            a2 = add(a2, ta)
            b2 = add(b2, tb)
        else:
            a3 = add(a3, ta)
            b3 = add(b3, tb)
    return fold4(a0, a1, a2, a3) > Float32(0.0) and fold4(b0, b1, b2, b3) > Float32(0.0)


@always_inline
def kinetic[DENSE: Bool = False](r: F32P, invm: F32P, d: Int) -> Float32:
    """1/2 sum_i invm_i r_i^2 (the product invm_i r_i rounded first; stated fold order); dense: 1/2 r . M^-1 r."""
    comptime if DENSE:
        return mul(Float32(0.5), quad4(invm, r, r, d))
    else:
        return mul(Float32(0.5), wdot4(invm, r, r, d))


struct _ChainFlow[DENSE: Bool](SplitFlow):
    """A chain's two flows (core/split_flow.mojo): the kick by the log density's gradient `g`, the drift by M^-1 r, the gradient and the
    log density `lp` at the new point. (Pointers with the untracked origin: bayes/models.mojo ModelPtr.)"""

    comptime W = DType.float32

    var m: ModelView
    var th: ModelPtr
    var r: ModelPtr
    var g: ModelPtr
    var invm: ModelPtr
    var lp: Float32

    @always_inline
    def __init__(out self, m: ModelView, th: F32P, r: F32P, g: F32P, invm: F32P):
        self.m = m
        self.th = model_ptr(th)
        self.r = model_ptr(r)
        self.g = model_ptr(g)
        self.invm = model_ptr(invm)
        self.lp = Float32(0.0)

    @always_inline
    def kick(mut self, h: Float32):
        for i in range(self.m.d):
            self.r[unsafe_offset=i] = add(self.r[unsafe_offset=i], mul(h, self.g[unsafe_offset=i]))

    @always_inline
    def drift(mut self, h: Float32):
        var d = self.m.d
        comptime if Self.DENSE:
            var invm = self.invm.unsafe_origin_cast[MutAnyOrigin]()
            var r = self.r.unsafe_origin_cast[MutAnyOrigin]()
            for i in range(d):
                self.th[unsafe_offset=i] = add(self.th[unsafe_offset=i], mul(h, dot4(invm.unsafe_offset(i * d), r, d)))
        else:
            for i in range(d):
                self.th[unsafe_offset=i] = add(self.th[unsafe_offset=i], mul(h, mul(self.invm[unsafe_offset=i], self.r[unsafe_offset=i])))

    @always_inline
    def force(mut self):
        self.lp = model_logp_grad(self.m, self.th.unsafe_origin_cast[MutAnyOrigin](), self.g.unsafe_origin_cast[MutAnyOrigin]())


@always_inline
def leapfrog[DENSE: Bool = False](m: ModelView, th: F32P, r: F32P, g: F32P, invm: F32P, eps: Float32) -> Float32:
    """One velocity-Verlet step of signed size `eps` (core/split_flow.mojo `split_leapfrog`): half kick, drift by M^-1 r, the
    gradient at the new point, half kick. Returns the new log density; `g` holds its gradient."""
    var flow = _ChainFlow[DENSE](m, th, r, g, invm)
    split_leapfrog(flow, mul(Float32(0.5), eps), eps)
    return flow.lp


@always_inline
def draw_momentum[DENSE: Bool = False](pl: Plan, c: Int, it: Int, purpose: Int, base: Int, r: F32P, sqrtm: F32P):
    """r_i = z_i sqrt(M_ii), z_i = normal(seed, chain, iteration, purpose, base + i); dense: r = L^-T z, `sqrtm` the
    factor L of M^-1."""
    comptime if DENSE:
        for i in range(pl.d):
            r[unsafe_offset=i] = bayes_normal(pl.seed_lo, pl.seed_hi, c, it, purpose, base + i)
        opt_backward_solve(sqrtm, pl.d, r)
    else:
        for i in range(pl.d):
            r[unsafe_offset=i] = mul(bayes_normal(pl.seed_lo, pl.seed_hi, c, it, purpose, base + i), sqrtm[unsafe_offset=i])


@always_inline
def accept_of(delta: Float32) -> Float32:
    """min(1, exp(delta)) with NaN -> 0 (H1)."""
    if delta != delta:
        return Float32(0.0)
    if delta >= Float32(0.0):
        return Float32(1.0)
    if delta == ninf():
        return Float32(0.0)
    return ex(delta)


@always_inline
def energy_delta(h: Float32, h0: Float32) -> Float32:
    """dH = H - H0 with a NaN H read as +inf (H3)."""
    if h != h:
        return pinf()
    var dh = sub(h, h0)
    if dh != dh:
        return pinf()
    return dh


@always_inline
def persists[DENSE: Bool = False](ra: F32P, rb: F32P, rho: F32P, invm: F32P, d: Int) -> Bool:
    """Stan's criterion (H4): (M^-1 ra) . rho > 0 and (M^-1 rb) . rho > 0."""
    comptime if DENSE:
        return both_positive_dense(invm, rho, ra, rb, d)
    else:
        var a = wdot4(invm, ra, rho, d)
        var b = wdot4(invm, rb, rho, d)
        return a > Float32(0.0) and b > Float32(0.0)


@always_inline
def _persists_sub[DENSE: Bool = False](ck_r: F32P, r_new: F32P, srho: F32P, ck_s: F32P, invm: F32P, d: Int) -> Bool:
    """H4 for the sub-subtree that starts at checkpoint leaf (momentum ck_r, running sum ck_s at it) and ends at the
    current leaf: its momentum sum is srho - ck_s + ck_r, formed word by word in that order (two folds share one
    pass: partials j mod 4, the stated order)."""
    comptime if DENSE:
        var span_rho = invm.unsafe_offset(3 * d * d)  # the dense block's scratch vector (`dense_words`)
        for j in range(d):
            span_rho[unsafe_offset=j] = add(sub(srho[unsafe_offset=j], ck_s[unsafe_offset=j]), ck_r[unsafe_offset=j])
        return both_positive_dense(invm, span_rho, ck_r, r_new, d)
    else:
        return _persists_sub_diag(ck_r, r_new, srho, ck_s, invm, d)


@always_inline
def _persists_sub_diag(ck_r: F32P, r_new: F32P, srho: F32P, ck_s: F32P, invm: F32P, d: Int) -> Bool:
    """`_persists_sub` with the diagonal inverse mass."""
    var a0 = Float32(0.0)
    var a1 = Float32(0.0)
    var a2 = Float32(0.0)
    var a3 = Float32(0.0)
    var b0 = Float32(0.0)
    var b1 = Float32(0.0)
    var b2 = Float32(0.0)
    var b3 = Float32(0.0)
    for j in range(d):
        var t = add(sub(srho[unsafe_offset=j], ck_s[unsafe_offset=j]), ck_r[unsafe_offset=j])
        var ta = mul(mul(invm[unsafe_offset=j], ck_r[unsafe_offset=j]), t)
        var tb = mul(mul(invm[unsafe_offset=j], r_new[unsafe_offset=j]), t)
        var lane = j - (j // 4) * 4
        if lane == 0:
            a0 = add(a0, ta)
            b0 = add(b0, tb)
        elif lane == 1:
            a1 = add(a1, ta)
            b1 = add(b1, tb)
        elif lane == 2:
            a2 = add(a2, ta)
            b2 = add(b2, tb)
        else:
            a3 = add(a3, ta)
            b3 = add(b3, tb)
    var a = add(add(a0, a1), add(a2, a3))
    var b = add(add(b0, b1), add(b2, b3))
    return a > Float32(0.0) and b > Float32(0.0)


@always_inline
def _bits(x: Int) -> Int:
    """The number of one bits of a non-negative Int (x < 2^31 here: a leaf index)."""
    var v = x
    var c = 0
    while v > 0:
        c += v & 1
        v = v >> 1
    return c


# ================================================================ the transitions


@always_inline
def word_unit(pl: Plan, c: Int, it: Int, word: Int) -> Float32:
    """Word `word` of iteration `it`'s transition as a uniform in [0, 1) (bayes/stream.mojo THE TRANSITION'S WORDS)."""
    return bayes_unit(pl.seed_lo, pl.seed_hi, c, it, BAYES_P_TRANSITION, word)


@always_inline
def word_normal(pl: Plan, c: Int, it: Int, index: Int) -> Float32:
    """Normal `index` of iteration `it`'s transition: its words 2 index and 2 index + 1."""
    return bayes_normal(pl.seed_lo, pl.seed_hi, c, it, BAYES_P_TRANSITION, index)


@always_inline
def aux_words(own: OwnWords, m: ModelView) -> F32P:
    """The sampler's own constants (PL_AUX), behind the model's words in data buffer `a`."""
    return m.a.unsafe_origin_cast[MutAnyOrigin]().unsafe_offset(own.aux)


@always_inline
def rwm_transition(pl: Plan, m: ModelView, c: Int, it: Int, ws: F32P, nv: Int) -> Trans:
    """Random-walk Metropolis: theta' = theta + s z, z ~ Normal(0, I), s the chain's step (the sampler's scale, which
    dual averaging moves during warmup when adapt_scale is set); accept on H1 with log ratio
    log p(theta') - log p(theta)."""
    var d = pl.d
    var th = _vec(ws, d, BV_POS)
    var wth = _vec(ws, d, BV_WTH)
    var wg = _vec(ws, d, BV_WG)
    var sc = _sc(ws, nv, d)
    var step = sc[unsafe_offset=BS_EPS]
    for i in range(d):
        wth[unsafe_offset=i] = add(th[unsafe_offset=i], mul(step, bayes_normal(pl.seed_lo, pl.seed_hi, c, it, BAYES_P_PROPOSAL, i)))
    var lp = model_logp_grad(m, wth, wg)
    var a = accept_of(sub(lp, sc[unsafe_offset=BS_LOGP]))
    var u = bayes_unit(pl.seed_lo, pl.seed_hi, c, it, BAYES_P_ACCEPT, 0)
    if u < a:
        copyv(th, wth, d)
        copyv(_vec(ws, d, BV_GRAD), wg, d)
        sc[unsafe_offset=BS_LOGP] = lp
    return Trans(a, 0, False, 0)


@always_inline
def hmc_steps(pl: Plan, eps: Float32) -> Int:
    """The leapfrog count (H9): num_steps when given, else ceil(trajectory_length / eps) in [1, MAX]."""
    if pl.nsteps > 0:
        return pl.nsteps
    var q = div(pl.traj, eps)
    if not (q < Float32(BAYES_MAX_HMC_STEPS)):
        return BAYES_MAX_HMC_STEPS
    var l = Int(q)
    if Float32(l) < q:
        l += 1
    return l if l >= 1 else 1


@always_inline
def hmc_transition[DENSE: Bool](pl: Plan, m: ModelView, c: Int, it: Int, ws: F32P, nv: Int) -> Trans:
    """HMC with L leapfrog steps (H9) from a fresh momentum; accept on H1 with -dH.
    WITH L = 1 IT IS MALA, exactly, for tau = eps^2 / 2. The momentum is r = M^1/2 z; the half kick and the drift give
    theta' = theta + eps M^-1 (r + eps/2 g) = theta + tau M^-1 g + sqrt(2 tau) M^-1/2 z, MALA's proposal. The momentum
    after the second half kick is r' = r + eps/2 (g + g'). The proposal back from theta' needs the normal z' with
    theta = theta' + tau M^-1 g' + eps M^-1/2 z', so z' = -M^-1/2 (r + eps/2 g + eps/2 g') = -M^-1/2 r'. The two proposal
    densities have one normalizing constant, so log q(theta | theta') - log q(theta' | theta) = (|z|^2 - |z'|^2) / 2 =
    K(r) - K(r'), and MALA's log ratio log p(theta') - log p(theta) + K(r) - K(r') is -dH."""
    var d = pl.d
    var th = _vec(ws, d, BV_POS)
    var g = _vec(ws, d, BV_GRAD)
    var invm = mass_inv[DENSE](ws, d, nv)
    var wth = _vec(ws, d, BV_WTH)
    var wr = _vec(ws, d, BV_WR)
    var wg = _vec(ws, d, BV_WG)
    var sc = _sc(ws, nv, d)
    var eps = sc[unsafe_offset=BS_EPS]
    draw_momentum[DENSE](pl, c, it, BAYES_P_MOMENTUM, 0, wr, mass_root[DENSE](ws, d, nv))
    var h0 = sub(kinetic[DENSE](wr, invm, d), sc[unsafe_offset=BS_LOGP])
    copyv(wth, th, d)
    copyv(wg, g, d)
    var lp = sc[unsafe_offset=BS_LOGP]
    var steps = hmc_steps(pl, eps)
    for _ in range(steps):  # the trajectory's leapfrog steps (an iteration bound)
        lp = leapfrog[DENSE](m, wth, wr, wg, invm, eps)
    var dh = energy_delta(sub(kinetic[DENSE](wr, invm, d), lp), h0)
    var diverging = dh > BAYES_MAX_DELTA_H
    var a = accept_of(-dh)
    var u = bayes_unit(pl.seed_lo, pl.seed_hi, c, it, BAYES_P_ACCEPT, 0)
    if u < a:
        copyv(th, wth, d)
        copyv(g, wg, d)
        sc[unsafe_offset=BS_LOGP] = lp
    return Trans(a, steps, diverging, 0)


@always_inline
def nuts_transition[DENSE: Bool](pl: Plan, m: ModelView, c: Int, it: Int, ws: F32P, nv: Int) -> Trans:
    """One NUTS transition (H2 - H7): the trajectory doubles in a random direction until a U-turn, a divergence
    or the depth bound; the next state is drawn by the multinomial rules H5 and H6."""
    var d = pl.d
    var th = _vec(ws, d, BV_POS)
    var g = _vec(ws, d, BV_GRAD)
    var invm = mass_inv[DENSE](ws, d, nv)
    var thl = _vec(ws, d, BV_THL)
    var rl = _vec(ws, d, BV_RL)
    var gl = _vec(ws, d, BV_GL)
    var thr = _vec(ws, d, BV_THR)
    var rr = _vec(ws, d, BV_RR)
    var gr = _vec(ws, d, BV_GR)
    var prop = _vec(ws, d, BV_PROP)
    var propg = _vec(ws, d, BV_PROPG)
    var subp = _vec(ws, d, BV_SUBP)
    var subg = _vec(ws, d, BV_SUBG)
    var rho = _vec(ws, d, BV_RHO)
    var srho = _vec(ws, d, BV_SRHO)
    var wth = _vec(ws, d, BV_WTH)
    var wr = _vec(ws, d, BV_WR)
    var wg = _vec(ws, d, BV_WG)
    var ckr = _vec(ws, d, BV_CK)
    var cks = _vec(ws, d, BV_CK + pl.depth)
    var sc = _sc(ws, nv, d)
    var eps = sc[unsafe_offset=BS_EPS]
    draw_momentum[DENSE](pl, c, it, BAYES_P_MOMENTUM, 0, rl, mass_root[DENSE](ws, d, nv))
    var lp0 = sc[unsafe_offset=BS_LOGP]
    var h0 = sub(kinetic[DENSE](rl, invm, d), lp0)
    copyv(rr, rl, d)
    copyv(rho, rl, d)
    copyv(thl, th, d)
    copyv(thr, th, d)
    copyv(prop, th, d)
    copyv(gl, g, d)
    copyv(gr, g, d)
    copyv(propg, g, d)
    var lpl = lp0
    var lpr = lp0
    var plp = lp0
    var log_w = Float32(0.0)
    var depth = 0
    var leaps = 0
    var acc_sum = Float32(0.0)
    var acc_n = 0
    var diverging = False
    while depth < pl.depth:  # H7: the doublings (an iteration bound)
        var forward = bayes_unit(pl.seed_lo, pl.seed_hi, c, it, BAYES_P_DIRECTION, depth) < Float32(0.5)
        var step = eps if forward else -eps
        var wlp: Float32
        if forward:
            copyv(wth, thr, d)
            copyv(wr, rr, d)
            copyv(wg, gr, d)
            wlp = lpr
        else:
            copyv(wth, thl, d)
            copyv(wr, rl, d)
            copyv(wg, gl, d)
            wlp = lpl
        zerov(srho, d)
        var sub_w = ninf()
        var slp = wlp
        var valid = True
        var size = 1 << depth
        for k in range(size):  # the subtree's leaves, in time order from its root
            wlp = leapfrog[DENSE](m, wth, wr, wg, invm, step)
            leaps += 1
            var dh = energy_delta(sub(kinetic[DENSE](wr, invm, d), wlp), h0)
            acc_sum = add(acc_sum, accept_of(-dh))
            acc_n += 1
            if dh > BAYES_MAX_DELTA_H:  # H3
                diverging = True
                valid = False
                break
            var lw = -dh
            if k == 0:
                copyv(subp, wth, d)
                copyv(subg, wg, d)
                slp = wlp
                sub_w = lw
            else:
                var nw = lse_pair(sub_w, lw)
                var u = bayes_unit(pl.seed_lo, pl.seed_hi, c, it, BAYES_P_SUBTREE, leaps - 1)
                if u < ex(sub(lw, nw)):  # H5
                    copyv(subp, wth, d)
                    copyv(subg, wg, d)
                    slp = wlp
                sub_w = nw
            for j in range(d):
                srho[unsafe_offset=j] = add(srho[unsafe_offset=j], wr[unsafe_offset=j])
            var idx_max = _bits(k >> 1)
            if (k & 1) == 0:
                copyv(ckr.unsafe_offset(idx_max * d), wr, d)
                copyv(cks.unsafe_offset(idx_max * d), srho, d)
            var idx_min = idx_max - _bits(((~k) & (k + 1)) - 1) + 1
            var i = idx_max
            while i >= idx_min:  # H4: the completed sub-subtrees that end at this leaf, largest index first
                if not _persists_sub[DENSE](ckr.unsafe_offset(i * d), wr, srho, cks.unsafe_offset(i * d), invm, d):
                    valid = False
                    break
                i -= 1
            if not valid:
                break
        if not valid:
            break
        if forward:
            copyv(thr, wth, d)
            copyv(rr, wr, d)
            copyv(gr, wg, d)
            lpr = wlp
        else:
            copyv(thl, wth, d)
            copyv(rl, wr, d)
            copyv(gl, wg, d)
            lpl = wlp
        var take = sub_w > log_w
        if not take:  # H6
            var u = bayes_unit(pl.seed_lo, pl.seed_hi, c, it, BAYES_P_TOP, depth)
            take = u < ex(sub(sub_w, log_w))
        if take:
            copyv(prop, subp, d)
            copyv(propg, subg, d)
            plp = slp
        log_w = lse_pair(log_w, sub_w)
        for j in range(d):
            rho[unsafe_offset=j] = add(rho[unsafe_offset=j], srho[unsafe_offset=j])
        depth += 1
        if not persists[DENSE](rl, rr, rho, invm, d):  # H4 on the whole trajectory
            break
    copyv(th, prop, d)
    copyv(g, propg, d)
    sc[unsafe_offset=BS_LOGP] = plp
    var a = div(acc_sum, Float32(acc_n)) if acc_n > 0 else Float32(0.0)
    return Trans(a, leaps, diverging, depth)


# ================================================================ the slice samplers (GROUP_SLICE)


@always_inline
def slice_line[GRAM: Bool](pl: Plan, m: ModelView, c: Int, it: Int, ws: F32P, nv: Int, steps_out: Int, axis: Int, words: Int,
                           mut steps: Int) -> Bool:
    """One slice update along a line through the current point x (Neal, Slice sampling, 2003: figures 3 and 5): the
    line is coordinate `axis`, or for -1 the unit vector in BV_R. With the height log p(x) + log u0 and the width w =
    step_size, the interval (-w u1, w - w u1) holds t = 0; it is widened by w on the left at most J times and on the
    right at most `max_steps_out` - J times, J = floor((max_steps_out + 1) u2), while the end is inside (H12); then a
    uniform t of it is taken if it is inside, else it becomes the end on its own side of 0. u0, u1, u2 are the words
    `words` .. `words` + 2, each t the next. `steps` counts the density evaluations. False: no point was taken."""
    var d = pl.d
    var th = _vec(ws, d, BV_POS)
    var line = _vec(ws, d, BV_R)
    var wth = _vec(ws, d, BV_WTH)
    var wg = _vec(ws, d, BV_WG)
    var sc = _sc(ws, nv, d)
    var height = add(sc[unsafe_offset=BS_LOGP], lg(word_unit(pl, c, it, words)))
    var width = pl.eps0
    var lo = -mul(width, word_unit(pl, c, it, words + 1))
    var hi = add(lo, width)
    var left = Int(mul(Float32(steps_out + 1), word_unit(pl, c, it, words + 2)))
    var right = steps_out - left
    var word = words + 3
    copyv(wth, th, d)
    for _ in range(steps_out + BAYES_SLICE_SHRINKS):  # H12: one evaluation each (an iteration bound)
        var widen_left = left > 0
        var widen_right = not widen_left and right > 0
        var t = lo if widen_left else hi
        if not widen_left and not widen_right:
            t = add(lo, mul(sub(hi, lo), word_unit(pl, c, it, word)))
            word += 1
        if axis < 0:
            for i in range(d):
                wth[unsafe_offset=i] = add(th[unsafe_offset=i], mul(t, line[unsafe_offset=i]))
        else:
            wth[unsafe_offset=axis] = add(th[unsafe_offset=axis], t)
        var lp = model_logp_grad[GRAM](m, wth, wg)
        steps += 1
        var inside = lp > height
        if widen_left:
            left = left - 1 if inside else 0
            if inside:
                lo = sub(lo, width)
        elif widen_right:
            right = right - 1 if inside else 0
            if inside:
                hi = add(hi, width)
        elif inside:
            copyv(th, wth, d)
            copyv(_vec(ws, d, BV_GRAD), wg, d)
            sc[unsafe_offset=BS_LOGP] = lp
            return True
        elif t < Float32(0.0):
            lo = t
        else:
            hi = t
    return False


@always_inline
def slice_transition(pl: Plan, own: OwnWords, m: ModelView, c: Int, it: Int, ws: F32P, nv: Int) -> Trans:
    """Slice sampling along a uniform random direction z / |z| (Neal 2003, section 5). Draws: z's d normals, then
    `slice_line`'s uniforms."""
    var d = pl.d
    var line = _vec(ws, d, BV_R)
    for i in range(d):
        line[unsafe_offset=i] = word_normal(pl, c, it, i)
    var norm = sq(dot4(line, line, d))
    if not (norm > Float32(0.0)):
        return Trans(Float32(1.0), 0, False, 0)  # no direction was drawn: the point is kept
    for i in range(d):
        line[unsafe_offset=i] = div(line[unsafe_offset=i], norm)
    var steps = 0
    var moved = slice_line[False](pl, m, c, it, ws, nv, own.steps_out, -1, 2 * d, steps)
    return Trans(Float32(1.0) if moved else Float32(0.0), steps, not moved, 0)


@always_inline
def elliptical_transition(pl: Plan, mu: F32P, m: ModelView, c: Int, it: Int, ws: F32P, nv: Int) -> Trans:
    """Elliptical slice sampling (Murray, Adams and MacKay 2010, figure 2) with the normal N(mu, L L^T) whose mean and
    factor are the sampler's constants (`aux_words`: d words, then d x d). The likelihood is the target over that normal,
    l(x) = log p(x) + |w|^2 / 2, w = L^-1 (x - mu), so the chain leaves the target invariant whatever the normal is, and is
    the paper's when the normal is the target's prior. The ellipse is mu + (x - mu) cos a + L z sin a, on which w is w cos a + z sin a, so no
    proposal solves with L. Draws: z's d normals, the height, the first angle 2 pi u, then an angle a shrinkage."""
    var d = pl.d
    var th = _vec(ws, d, BV_POS)
    var z = _vec(ws, d, BV_R)
    var nu = _vec(ws, d, BV_RL)
    var w = _vec(ws, d, BV_RR)
    var off = _vec(ws, d, BV_THL)
    var wth = _vec(ws, d, BV_WTH)
    var wg = _vec(ws, d, BV_WG)
    var sc = _sc(ws, nv, d)
    var root = mu.unsafe_offset(d)
    for i in range(d):
        z[unsafe_offset=i] = word_normal(pl, c, it, i)
        off[unsafe_offset=i] = sub(th[unsafe_offset=i], mu[unsafe_offset=i])
    for i in range(d):
        nu[unsafe_offset=i] = dot4(root.unsafe_offset(i * d), z, i + 1)
    copyv(w, off, d)
    pmx_forward_solve(root, d, d, w)
    var height = add(add(sc[unsafe_offset=BS_LOGP], mul(Float32(0.5), dot4(w, w, d))), lg(word_unit(pl, c, it, 2 * d)))
    var angle = mul(BAYES_TWO_PI, word_unit(pl, c, it, 2 * d + 1))
    var lo = sub(angle, BAYES_TWO_PI)
    var hi = angle
    for trial in range(BAYES_SLICE_SHRINKS):  # H12: one evaluation each (an iteration bound)
        var co = ftz(identical_cos(angle))
        var si = ftz(identical_sin(angle))
        for i in range(d):
            wth[unsafe_offset=i] = add(mu[unsafe_offset=i], add(mul(off[unsafe_offset=i], co), mul(nu[unsafe_offset=i], si)))
        var lp = model_logp_grad(m, wth, wg)
        var p0 = Float32(0.0)
        var p1 = Float32(0.0)
        var p2 = Float32(0.0)
        var p3 = Float32(0.0)
        for i in range(d):
            var v = add(mul(w[unsafe_offset=i], co), mul(z[unsafe_offset=i], si))
            var term = mul(v, v)
            var lane = i - (i // 4) * 4
            if lane == 0:
                p0 = add(p0, term)
            elif lane == 1:
                p1 = add(p1, term)
            elif lane == 2:
                p2 = add(p2, term)
            else:
                p3 = add(p3, term)
        if add(lp, mul(Float32(0.5), fold4(p0, p1, p2, p3))) > height:
            copyv(th, wth, d)
            copyv(_vec(ws, d, BV_GRAD), wg, d)
            sc[unsafe_offset=BS_LOGP] = lp
            return Trans(Float32(1.0), trial + 1, False, 0)
        if angle < Float32(0.0):
            lo = angle
        else:
            hi = angle
        angle = add(lo, mul(sub(hi, lo), word_unit(pl, c, it, 2 * d + 2 + trial)))
    return Trans(Float32(0.0), BAYES_SLICE_SHRINKS, True, 0)


@always_inline
def gibbs_transition(pl: Plan, own: OwnWords, kernels: F32P, m: ModelView, c: Int, it: Int, ws: F32P, nv: Int) -> Trans:
    """A Gibbs sweep: every coordinate in order, each given the newest value of the others, by the kernel its site has
    (SWEEP_*): a draw of its normal full conditional, of the precision h and the mean theta_j + slope / h
    (bayes/models.mojo `model_conditional`); a slice update of the coordinate; or one random-walk Metropolis step of the
    whole site with the standard deviation `scale`. Coordinate j owns the words BAYES_SWEEP_WORDS j onward: its normal the
    first two, a walk's coin the third of the site's first coordinate, a slice its uniforms from the first. The acceptance
    reported is the walks' mean, 1 where there is none.
    THE COST. A conjugate draw reads its own conditional and no density; the log density is formed once behind a run of
    them, where a walk, a slice or the draw's own report reads it. A linear regression is read from its sufficient
    statistics (`segment_body` hands their view), so its sweep costs d^2 and no row."""
    var d = pl.d
    var th = _vec(ws, d, BV_POS)
    var g = _vec(ws, d, BV_GRAD)
    var wth = _vec(ws, d, BV_WTH)
    var wg = _vec(ws, d, BV_WG)
    var sc = _sc(ws, nv, d)
    var ends = kernels.unsafe_offset(d)
    var steps = 0
    var walks = 0
    var acc_sum = Float32(0.0)
    var stuck = False
    # whether the log density kept is another point's (or, at the start, the rows' own sum, rounded otherwise)
    var stale = it == 0 and m.kind == MODEL_GRAM
    var j = 0
    while j <= d:  # the sweep (sequential by nature: a coordinate reads the ones moved before it), then its density
        var kernel = Int(kernels[unsafe_offset=j]) if j < d else SWEEP_DONE
        if kernel == SWEEP_CONJUGATE:
            var slope = Float32(0.0)
            var h = model_conditional(m, th, j, slope)
            var mean = add(th[unsafe_offset=j], div(slope, h))
            th[unsafe_offset=j] = add(mean, div(word_normal(pl, c, it, j * (BAYES_SWEEP_WORDS // 2)), sq(h)))
            stale = True
            steps += 1
            j += 1
            continue
        if stale:
            sc[unsafe_offset=BS_LOGP] = model_logp_grad[True](m, th, g)
            stale = False
        if kernel == SWEEP_DONE:
            break
        if kernel == SWEEP_WALK:
            var end = Int(ends[unsafe_offset=j])
            copyv(wth, th, d)
            for i in range(j, end):
                wth[unsafe_offset=i] = add(th[unsafe_offset=i], mul(pl.scale, word_normal(pl, c, it, i * (BAYES_SWEEP_WORDS // 2))))
            var lp = model_logp_grad[True](m, wth, wg)
            steps += 1
            var a = accept_of(sub(lp, sc[unsafe_offset=BS_LOGP]))
            if word_unit(pl, c, it, j * BAYES_SWEEP_WORDS + 2) < a:
                copyv(th, wth, d)
                copyv(g, wg, d)
                sc[unsafe_offset=BS_LOGP] = lp
            acc_sum = add(acc_sum, a)
            walks += 1
            j = end
            continue
        if not slice_line[True](pl, m, c, it, ws, nv, own.steps_out, j, j * BAYES_SWEEP_WORDS, steps):
            stuck = True
        j += 1
    return Trans(div(acc_sum, Float32(walks)) if walks > 0 else Float32(1.0), steps, stuck, 0)


# ================================================================ stochastic gradients (GROUP_STOCHASTIC)


@always_inline
def scheduled_step(pl: Plan, own: OwnWords, it: Int) -> Float32:
    """Iteration it's step size: step_size (offset + it)^-decay (Welling and Teh 2011), step_size itself at decay 0."""
    if own.decay == Float32(0.0):
        return pl.eps0
    return mul(pl.eps0, ex(mul(-own.decay, lg(add(own.offset, Float32(it))))))


@always_inline
def stochastic_gradient(pl: Plan, own: OwnWords, m: ModelView, c: Int, it: Int, k: Int, th: F32P, g: F32P):
    """The gradient at `th` into `g`: every row's, or the estimate of iteration it's minibatch k (bayes/models.mojo
    `Minibatch`; each takes whole blocks of its stream)."""
    if own.batch > 0:
        _ = model_batch_grad(m, th, g, Minibatch(own.batch, pl.seed_lo, pl.seed_hi, c, it, k * ((own.batch + 3) // 4)))
    else:
        _ = model_logp_grad(m, th, g)


@always_inline
def sgld_transition(pl: Plan, own: OwnWords, m: ModelView, c: Int, it: Int, ws: F32P, nv: Int) -> Trans:
    """Stochastic gradient Langevin dynamics: theta' = theta + e g + sqrt(2 T e) z with the gradient of a minibatch, no
    accept test (H13). (Welling and Teh write e / 2 for this e.) Draws: z's d normals."""
    var d = pl.d
    var th = _vec(ws, d, BV_POS)
    var wth = _vec(ws, d, BV_WTH)
    var wg = _vec(ws, d, BV_WG)
    var sc = _sc(ws, nv, d)
    var eps = scheduled_step(pl, own, it)
    sc[unsafe_offset=BS_EPS] = eps
    stochastic_gradient(pl, own, m, c, it, 0, th, wg)
    var noise = sq(mul(mul(Float32(2.0), own.temperature), eps))
    var ok = True
    for i in range(d):
        var x = add(add(th[unsafe_offset=i], mul(eps, wg[unsafe_offset=i])), mul(noise, word_normal(pl, c, it, i)))
        wth[unsafe_offset=i] = x
        ok = ok and finite(x)
    if ok:
        copyv(th, wth, d)
    return Trans(Float32(1.0) if ok else Float32(0.0), 1, not ok, 0)


@always_inline
def sghmc_transition(pl: Plan, own: OwnWords, m: ModelView, c: Int, it: Int, ws: F32P, nv: Int) -> Trans:
    """Stochastic gradient Hamiltonian Monte Carlo (Chen, Fox and Guestrin 2014, Algorithm 2 in the variables of their
    equation 15, eta = e the step size): v_0 ~ N(0, T e), then for i = 1 .. num_steps
        theta_i = theta_{i-1} + v_{i-1}
        v_i     = (1 - alpha) v_{i-1} + e g(theta_i) + sqrt(2 (alpha - beta) T e) n_i
    each gradient from its own minibatch, no accept test (H13), T = 1 the paper's. The momentum is drawn anew every
    iteration, so nothing reads v_num_steps: it is not formed, and an iteration reads num_steps - 1 gradients (one step
    alone would read none: num_steps is at least 2). Draws: v_0's d normals, then n_i's."""
    var d = pl.d
    var th = _vec(ws, d, BV_POS)
    var v = _vec(ws, d, BV_R)
    var wth = _vec(ws, d, BV_WTH)
    var wg = _vec(ws, d, BV_WG)
    var sc = _sc(ws, nv, d)
    var eps = scheduled_step(pl, own, it)
    sc[unsafe_offset=BS_EPS] = eps
    var heat = mul(own.temperature, eps)
    var start = sq(heat)
    var keep = sub(Float32(1.0), own.alpha)
    var noise = sq(mul(mul(Float32(2.0), sub(own.alpha, own.beta)), heat))
    for i in range(d):
        v[unsafe_offset=i] = mul(start, word_normal(pl, c, it, i))
        wth[unsafe_offset=i] = add(th[unsafe_offset=i], v[unsafe_offset=i])
    for k in range(1, pl.nsteps):  # the trajectory's steps after the first (an iteration bound)
        stochastic_gradient(pl, own, m, c, it, k - 1, wth, wg)
        for i in range(d):
            v[unsafe_offset=i] = add(add(mul(keep, v[unsafe_offset=i]), mul(eps, wg[unsafe_offset=i])),
                                     mul(noise, word_normal(pl, c, it, k * d + i)))
            wth[unsafe_offset=i] = add(wth[unsafe_offset=i], v[unsafe_offset=i])
    var ok = True
    for i in range(d):
        ok = ok and finite(wth[unsafe_offset=i])
    if ok:
        copyv(th, wth, d)
    return Trans(Float32(1.0) if ok else Float32(0.0), pl.nsteps, not ok, 0)


# ================================================================ parallel tempering (GROUP_LADDER)


@always_inline
def _replica(ws: F32P, d: Int, r: Int) -> F32P:
    """Replica r's position: the chain's own for the first, else a vector from BV_CK on (`ladder_depth`)."""
    return _vec(ws, d, BV_POS if r == 0 else BV_CK + r - 1)


@always_inline
def ladder_start(pl: Plan, ws: F32P, nv: Int):
    """Every replica at the chain's first point, with its log density."""
    var d = pl.d
    var replicas = pl.nsteps  # (the plan's word for a ladder: bayes/bayes_member.mojo `_own_words`)
    var lps = _vec(ws, d, BV_CK + replicas - 1)
    var sc = _sc(ws, nv, d)
    for r in range(replicas):
        lps[unsafe_offset=r] = sc[unsafe_offset=BS_LOGP]
        if r > 0:
            copyv(_replica(ws, d, r), _vec(ws, d, BV_POS), d)


@always_inline
def tempering_transition(pl: Plan, betas: F32P, m: ModelView, c: Int, it: Int, ws: F32P, nv: Int) -> Trans:
    """Parallel tempering (Geyer 1991; replica exchange): replica r samples p^b_r, b_0 = 1 the chain's own. Each takes a
    random-walk Metropolis step with its own proposal scale, then neighbours (r, r + 1), r of the iteration's parity,
    exchange their points with the probability min(1, exp((b_r - b_r+1)(log p(x_r+1) - log p(x_r)))). Draws: each
    replica's d normals, replica by replica, then the replicas' coins, then the exchanges'. Reported: the first
    replica's acceptance, and the exchanges made as the steps."""
    var d = pl.d
    var wth = _vec(ws, d, BV_WTH)
    var wg = _vec(ws, d, BV_WG)
    var replicas = pl.nsteps
    var scales = betas.unsafe_offset(replicas)
    var lps = _vec(ws, d, BV_CK + replicas - 1)
    var sc = _sc(ws, nv, d)
    var coins = 2 * replicas * d
    var first = Float32(0.0)
    for r in range(replicas):
        var x = _replica(ws, d, r)
        for i in range(d):
            wth[unsafe_offset=i] = add(x[unsafe_offset=i], mul(scales[unsafe_offset=r], word_normal(pl, c, it, r * d + i)))
        var lp = model_logp_grad(m, wth, wg)
        var a = accept_of(mul(betas[unsafe_offset=r], sub(lp, lps[unsafe_offset=r])))
        if word_unit(pl, c, it, coins + r) < a:
            copyv(x, wth, d)
            lps[unsafe_offset=r] = lp
        if r == 0:
            first = a
    var swaps = 0
    var low = it & 1
    while low + 1 < replicas:  # the exchanges of this parity
        var gap = sub(betas[unsafe_offset=low], betas[unsafe_offset=low + 1])
        var ratio = mul(gap, sub(lps[unsafe_offset=low + 1], lps[unsafe_offset=low]))
        if word_unit(pl, c, it, coins + replicas + low) < accept_of(ratio):
            var near = _replica(ws, d, low)
            var far = _replica(ws, d, low + 1)
            for i in range(d):
                var held = near[unsafe_offset=i]
                near[unsafe_offset=i] = far[unsafe_offset=i]
                far[unsafe_offset=i] = held
            var held_lp = lps[unsafe_offset=low]
            lps[unsafe_offset=low] = lps[unsafe_offset=low + 1]
            lps[unsafe_offset=low + 1] = held_lp
            swaps += 1
        low += 2
    sc[unsafe_offset=BS_LOGP] = lps[unsafe_offset=0]
    return Trans(first, swaps, False, 0)


# ================================================================ warmup: step size and mass matrix


@always_inline
def find_step_size[DENSE: Bool](pl: Plan, m: ModelView, c: Int, it: Int, ws: F32P, nv: Int):
    """Stan's init_stepsize (H8) at the chain's current point; draws (seed, chain, it, STEP_SEARCH, trial d + i)."""
    var d = pl.d
    var th = _vec(ws, d, BV_POS)
    var g = _vec(ws, d, BV_GRAD)
    var invm = mass_inv[DENSE](ws, d, nv)
    var sqrtm = mass_root[DENSE](ws, d, nv)
    var wth = _vec(ws, d, BV_WTH)
    var wr = _vec(ws, d, BV_WR)
    var wg = _vec(ws, d, BV_WG)
    var sc = _sc(ws, nv, d)
    var eps = sc[unsafe_offset=BS_EPS]
    var direction = 0
    for trial in range(BAYES_STEP_TRIALS):  # H8: at most 50 trials (an iteration bound)
        copyv(wth, th, d)
        copyv(wg, g, d)
        draw_momentum[DENSE](pl, c, it, BAYES_P_STEP_SEARCH, trial * d, wr, sqrtm)
        var h0 = sub(kinetic[DENSE](wr, invm, d), sc[unsafe_offset=BS_LOGP])
        var lp = leapfrog[DENSE](m, wth, wr, wg, invm, eps)
        var h = sub(kinetic[DENSE](wr, invm, d), lp)
        if h != h:
            h = pinf()
        var delta = sub(h0, h)
        if trial == 0:
            direction = 1 if delta > BAYES_LOG_08 else -1
        if direction == 1 and not (delta > BAYES_LOG_08):
            break
        if direction == -1 and not (delta < BAYES_LOG_08):
            break
        eps = mul(Float32(2.0), eps) if direction == 1 else mul(Float32(0.5), eps)
        if eps > Float32(1.0e7) or eps == Float32(0.0):
            sc[unsafe_offset=BS_STATUS] = Float32(STATUS_STEP_SEARCH)
            break
    sc[unsafe_offset=BS_EPS] = eps


@always_inline
def da_restart(ws: F32P, nv: Int, d: Int):
    """Dual averaging restarts at the current step: mu = log(10 eps), s_bar = x_bar = 0, count 0."""
    var sc = _sc(ws, nv, d)
    sc[unsafe_offset=BS_MU] = lg(mul(Float32(10.0), sc[unsafe_offset=BS_EPS]))
    sc[unsafe_offset=BS_SBAR] = Float32(0.0)
    sc[unsafe_offset=BS_XBAR] = Float32(0.0)
    sc[unsafe_offset=BS_DACOUNT] = Float32(0.0)


@always_inline
def da_update(pl: Plan, ws: F32P, nv: Int, accept: Float32):
    """Stan's learn_stepsize: t += 1, eta = 1 / (t + t0), s_bar = (1 - eta) s_bar + eta (delta - a),
    x = mu - s_bar sqrt(t) / gamma, x_bar = (1 - t^-kappa) x_bar + t^-kappa x, eps = exp(x); a above 1 is 1."""
    var d = pl.d
    var sc = _sc(ws, nv, d)
    var a = accept if accept < Float32(1.0) else Float32(1.0)
    var t = add(sc[unsafe_offset=BS_DACOUNT], Float32(1.0))
    sc[unsafe_offset=BS_DACOUNT] = t
    var eta = div(Float32(1.0), add(t, DA_T0))
    var sbar = add(mul(sub(Float32(1.0), eta), sc[unsafe_offset=BS_SBAR]), mul(eta, sub(pl.target, a)))
    sc[unsafe_offset=BS_SBAR] = sbar
    var x = sub(sc[unsafe_offset=BS_MU], div(mul(sbar, sq(t)), DA_GAMMA))
    var x_eta = ex(mul(-DA_KAPPA, lg(t)))
    sc[unsafe_offset=BS_XBAR] = add(mul(sub(Float32(1.0), x_eta), sc[unsafe_offset=BS_XBAR]), mul(x_eta, x))
    sc[unsafe_offset=BS_EPS] = ex(x)


@always_inline
def welford_add[DENSE: Bool](ws: F32P, nv: Int, d: Int):
    """One Welford step of the current point into the window's mean and squared-deviation sums (dense: Stan's
    co-moments, m2_ij += (x_i - mean_i after) (x_j - mean_j before), the lower triangle)."""
    var th = _vec(ws, d, BV_POS)
    var mean = _vec(ws, d, BV_WMEAN)
    var m2 = mass_sums[DENSE](ws, d, nv)
    var sc = _sc(ws, nv, d)
    var n = add(sc[unsafe_offset=BS_WCOUNT], Float32(1.0))
    sc[unsafe_offset=BS_WCOUNT] = n
    comptime if DENSE:
        var before = m2.unsafe_offset(d * d)  # the dense block's scratch vector: x - mean before
        for i in range(d):
            var delta = sub(th[unsafe_offset=i], mean[unsafe_offset=i])
            before[unsafe_offset=i] = delta
            mean[unsafe_offset=i] = add(mean[unsafe_offset=i], div(delta, n))
            var after = sub(th[unsafe_offset=i], mean[unsafe_offset=i])
            for j in range(i + 1):
                m2[unsafe_offset=i * d + j] = add(m2[unsafe_offset=i * d + j], mul(before[unsafe_offset=j], after))
    else:
        for i in range(d):
            var delta = sub(th[unsafe_offset=i], mean[unsafe_offset=i])
            mean[unsafe_offset=i] = add(mean[unsafe_offset=i], div(delta, n))
            m2[unsafe_offset=i] = add(m2[unsafe_offset=i], mul(delta, sub(th[unsafe_offset=i], mean[unsafe_offset=i])))


@always_inline
def window_mass_dense(ws: F32P, d: Int, nv: Int, w1: Float32, w2: Float32, nm1: Float32) -> Bool:
    """The dense M^-1 of a window's co-moments, w1 cov + w2 I in both triangles, and its Cholesky factor. False when
    float32 finds a pivot that is not positive."""
    var invm = mass_inv[True](ws, d, nv)
    var root = mass_root[True](ws, d, nv)
    var m2 = mass_sums[True](ws, d, nv)
    for i in range(d):
        for j in range(i + 1):
            var v = mul(w1, div(m2[unsafe_offset=i * d + j], nm1))
            if i == j:
                v = add(v, w2)
            invm[unsafe_offset=i * d + j] = v
            invm[unsafe_offset=j * d + i] = v
            root[unsafe_offset=i * d + j] = v
    return pmx_cholesky(root, d, d)


@always_inline
def window_end_body[DENSE: Bool = False](pl: Plan, m: ModelView, c: Int, it: Int, ws: F32P):
    """The end of a slow adaptation window (Stan): M^-1 = (n / (n + 5)) var + 1e-3 (5 / (n + 5)), var the sample
    variance (n - 1), or the sample covariance of a dense run, whose second term is on the diagonal; the Welford sums
    reset; a new step-size search; dual averaging restarts."""
    var d = pl.d
    var nv = workspace_vectors(pl.depth)
    var sc = _sc(ws, nv, d)
    if sc[unsafe_offset=BS_STATUS] != Float32(0.0):
        return
    var mean = _vec(ws, d, BV_WMEAN)
    var m2 = mass_sums[DENSE](ws, d, nv)
    var n = sc[unsafe_offset=BS_WCOUNT]
    if n >= Float32(2.0):
        var w1 = div(n, add(n, Float32(5.0)))
        var w2 = mul(Float32(1.0e-3), div(Float32(5.0), add(n, Float32(5.0))))
        var nm1 = sub(n, Float32(1.0))
        comptime if DENSE:
            if not window_mass_dense(ws, d, nv, w1, w2, nm1):
                sc[unsafe_offset=BS_STATUS] = Float32(STATUS_DENSE_MASS)
                return
        else:
            var invm = _vec(ws, d, BV_INVM)
            var sqrtm = _vec(ws, d, BV_SQRTM)
            for i in range(d):
                var v = add(mul(w1, div(m2[unsafe_offset=i], nm1)), w2)
                invm[unsafe_offset=i] = v
                sqrtm[unsafe_offset=i] = div(Float32(1.0), sq(v))
    zerov(mean, d)
    comptime if DENSE:
        zerov(m2, d * d)
    else:
        zerov(m2, d)
    sc[unsafe_offset=BS_WCOUNT] = Float32(0.0)
    if pl.adapt_step:
        find_step_size[DENSE](pl, m, c, it, ws, nv)
        da_restart(ws, nv, d)


@always_inline
def warmup_end_body(pl: Plan, ws: F32P):
    """The end of warmup: the step becomes exp(x_bar) (the dual average)."""
    var d = pl.d
    var nv = workspace_vectors(pl.depth)
    var sc = _sc(ws, nv, d)
    if sc[unsafe_offset=BS_STATUS] != Float32(0.0):
        return
    if pl.adapt_step and sc[unsafe_offset=BS_DACOUNT] > Float32(0.0):
        sc[unsafe_offset=BS_EPS] = ex(sc[unsafe_offset=BS_XBAR])


@always_inline
def init_body[DENSE: Bool = False, LADDER: Bool = False](pl: Plan, m: ModelView, c: Int, ws: F32P, init: F32P):
    """A chain's start: unit mass matrix, the step `step_size` (a random walk's scale), the initial point (the caller's
    row `c` of `init`, or uniform(-2, 2) in every unconstrained coordinate, up to 100 attempts until the log density and
    its gradient are finite: attempt a draws (seed, chain, a, INIT_POS, i)), then the first step-size search and dual
    averaging. LADDER: a tempering run, whose replicas start at that point and whose step is not tuned."""
    var d = pl.d
    var nv = workspace_vectors(pl.depth)
    zerov(ws, pl.stride)
    var th = _vec(ws, d, BV_POS)
    var g = _vec(ws, d, BV_GRAD)
    var invm = mass_inv[DENSE](ws, d, nv)
    var sqrtm = mass_root[DENSE](ws, d, nv)
    var sc = _sc(ws, nv, d)
    var unit = d + 1 if DENSE else 1  # the diagonal's step in a dense run's matrices (their other words are zero)
    for i in range(d):
        invm[unsafe_offset=i * unit] = Float32(1.0)
        sqrtm[unsafe_offset=i * unit] = Float32(1.0)
    sc[unsafe_offset=BS_EPS] = pl.scale if pl.algo == ALGO_RWM else pl.eps0
    var ok = False
    if pl.has_init:
        copyv(th, init.unsafe_offset(c * d), d)
        var lp = model_logp_grad(m, th, g)
        ok = finite(lp)
        for i in range(d):
            ok = ok and finite(g[unsafe_offset=i])
        sc[unsafe_offset=BS_LOGP] = lp
        if not ok:
            sc[unsafe_offset=BS_STATUS] = Float32(STATUS_BAD_INIT)
            return
    else:
        for a in range(BAYES_INIT_ATTEMPTS):  # the attempts (an iteration bound)
            for i in range(d):
                var u = bayes_unit(pl.seed_lo, pl.seed_hi, c, a, BAYES_P_INIT_POS, i)
                th[unsafe_offset=i] = add(Float32(-2.0), mul(Float32(4.0), u))
            var lp = model_logp_grad(m, th, g)
            ok = finite(lp)
            for i in range(d):
                ok = ok and finite(g[unsafe_offset=i])
            sc[unsafe_offset=BS_LOGP] = lp
            if ok:
                break
        if not ok:
            sc[unsafe_offset=BS_STATUS] = Float32(STATUS_NO_INIT)
            return
    comptime if LADDER:
        ladder_start(pl, ws, nv)
    else:
        if pl.algo != ALGO_RWM and pl.adapt_step and pl.warmup > 0:
            find_step_size[DENSE](pl, m, c, 0, ws, nv)
        da_restart(ws, nv, d)


@always_inline
def group_transition[DENSE: Bool, GROUP: Int](pl: Plan, own: OwnWords, aux: F32P, m: ModelView, c: Int, it: Int, ws: F32P,
                                              nv: Int) -> Trans:
    """Iteration `it` of chain c by the run's sampler, one of the compiled group's. `own` and `aux` (the sampler's words and
    constants) are read by the groups that have them."""
    comptime if GROUP == GROUP_SLICE:
        if pl.algo == ALGO_SLICE:
            return slice_transition(pl, own, m, c, it, ws, nv)
        return elliptical_transition(pl, aux, m, c, it, ws, nv)
    elif GROUP == GROUP_SWEEP:
        return gibbs_transition(pl, own, aux, m, c, it, ws, nv)
    elif GROUP == GROUP_STOCHASTIC:
        if pl.algo == ALGO_SGLD:
            return sgld_transition(pl, own, m, c, it, ws, nv)
        return sghmc_transition(pl, own, m, c, it, ws, nv)
    elif GROUP == GROUP_LADDER:
        return tempering_transition(pl, aux, m, c, it, ws, nv)
    else:
        if pl.algo == ALGO_RWM:
            return rwm_transition(pl, m, c, it, ws, nv)
        if pl.algo == ALGO_HMC:
            return hmc_transition[DENSE](pl, m, c, it, ws, nv)
        return nuts_transition[DENSE](pl, m, c, it, ws, nv)


@always_inline
def segment_body[DENSE: Bool, GROUP: Int](pl: Plan, own: OwnWords, m: ModelView, c: Int, it0: Int, it1: Int, ws: F32P,
                                          out_u: F32P, ef: F32P, ei: I64P):
    """Iterations it0 .. it1 - 1 of chain c: the transition, then (warmup) the step-size update and the Welford
    step inside the slow windows, or (sampling) the kept draw and its extra fields. The window ends and the end of
    warmup are their own bodies, run by the driver between segments. The samplers of the other groups tune nothing:
    their warmup is the iterations alone. A stochastic run has no log density of its own, so a kept draw's is
    evaluated, over every row, only where the run answers it. A sweep over a linear regression reads its sufficient
    statistics in the rows' place (`own.gram`), chosen here once, outside the iterations."""
    var d = pl.d
    var nv = workspace_vectors(pl.depth)
    var sc = _sc(ws, nv, d)
    var cs = pl.chains * pl.kept
    var aux = aux_words(own, m)
    var target = m
    comptime if GROUP == GROUP_SWEEP:
        if own.gram > 0:
            target = gram_view(m, m.a.unsafe_origin_cast[MutAnyOrigin]().unsafe_offset(own.gram))
    for it in range(it0, it1):  # the segment's iterations (sequential by nature: a Markov chain)
        if sc[unsafe_offset=BS_STATUS] != Float32(0.0):
            return
        var tr = group_transition[DENSE, GROUP](pl, own, aux, target, c, it, ws, nv)
        if it < pl.warmup:
            comptime if GROUP == GROUP_TRAJECTORY:
                if pl.adapt_step:
                    da_update(pl, ws, nv, tr.accept)
                if pl.adapt_mass and it >= pl.win_lo and it < pl.win_hi:
                    welford_add[DENSE](ws, nv, d)
            continue
        var j = it - pl.warmup
        if (j + 1) % pl.thin != 0:
            continue
        var s = j // pl.thin
        var at = c * pl.kept + s
        copyv(out_u.unsafe_offset(at * d), _vec(ws, d, BV_POS), d)
        comptime if GROUP == GROUP_STOCHASTIC:
            if own.energy:
                sc[unsafe_offset=BS_LOGP] = model_logp_grad(m, _vec(ws, d, BV_POS), _vec(ws, d, BV_WG))
        ef[unsafe_offset=EF_ACCEPT * cs + at] = tr.accept
        ef[unsafe_offset=EF_ENERGY * cs + at] = -sc[unsafe_offset=BS_LOGP]
        ei[unsafe_offset=EI_DIVERGING * cs + at] = Int64(1) if tr.diverging else Int64(0)
        ei[unsafe_offset=EI_STEPS * cs + at] = Int64(tr.steps)
        ei[unsafe_offset=EI_DEPTH * cs + at] = Int64(tr.depth)


@always_inline
def final_body[LANGEVIN: Bool](pl: Plan, c: Int, ws: F32P, pos: F32P, step: F32P, invm_out: F32P, status: F32P):
    """A chain's last state: its position (d), step size, inverse mass diagonal (d; the d x d matrix of a dense run)
    and status word. LANGEVIN: a MALA run, whose step size is eps^2 / 2 (`hmc_transition`)."""
    var d = pl.d
    var nv = workspace_vectors(pl.depth)
    var sc = _sc(ws, nv, d)
    copyv(pos.unsafe_offset(c * d), _vec(ws, d, BV_POS), d)
    if pl.dense:  # once per chain, after its last iteration
        copyv(invm_out.unsafe_offset(c * d * d), mass_inv[True](ws, d, nv), d * d)
    else:
        copyv(invm_out.unsafe_offset(c * d), _vec(ws, d, BV_INVM), d)
    comptime if LANGEVIN:
        step[unsafe_offset=c] = mul(Float32(0.5), mul(sc[unsafe_offset=BS_EPS], sc[unsafe_offset=BS_EPS]))
    else:
        step[unsafe_offset=c] = sc[unsafe_offset=BS_EPS]
    status[unsafe_offset=c] = sc[unsafe_offset=BS_STATUS]
