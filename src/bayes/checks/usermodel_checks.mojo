# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Native checks of mojolearn.bayes.UserModel (lane nf-usermodels, 2026-12-01). Suite bodies only (`run_checks`);
the TestSuite entry is usermodel/checks/usermodel_check.mojo. Needs bayes/usermodel_hooks.patch applied.

THE INVARIANT (derived here, no oracle): the user program -1/2 sum((x - m)^2) (usermodel/checks/usermodel_suite.mojo
`gauss_record`) and the built-in MODEL_MVN with loc m and the identity covariance give the same log density and the
same gradient WORD FOR WORD: the precision is exactly the identity, so the built-in row folds return r_i itself, the
two sums fold the same terms r_i r_i into the same partials (i mod 4), -0.5 S and -(0.5 S) are the same word, and
the reverse sweep's -0.5 r + -0.5 r is exactly -r. So NUTS, HMC and random-walk Metropolis give the same draws,
extra fields and last state for both, for every chain. On a GPU build the device column of the user model equals
its host column word for word.
"""
from checks.native_tests.testsuite_cases import CPU_COLUMN_BUILD, require
from bayes.checks.sampler_checks import Outputs, run_case, same_outputs
from bayes.models import MODEL_MVN, MODEL_MAX_SITES
from bayes.samplers import (
    ALGO_RWM, ALGO_HMC, ALGO_NUTS, PL_ALGO, PL_KIND, PL_N, PL_P, PL_D, PL_INTERCEPT, PL_S0, PL_S1, PL_S2, PL_CHAINS,
    PL_WARMUP, PL_SAMPLES, PL_THIN, PL_KEPT, PL_SEED_LO, PL_SEED_HI, PL_EPS0, PL_ADAPT_STEP, PL_ADAPT_MASS,
    PL_TARGET, PL_DEPTH, PL_NSTEPS, PL_TRAJ, PL_SCALE, PL_HAS_INIT, PL_STRIDE, EF_COUNT, EI_COUNT,
    workspace_stride, word_of,
)
from bayes.run import McmcRequest, run_host
from bayes.device import run_device
from bayes.usermodel_body import MODEL_USER, user_scratch_words, user_site_size
from usermodel.checks.usermodel_suite import gauss_record
from usermodel.lower import um_lower_record


def run_user(algo: Int, plan: List[Float32], d: Int, chains: Int, warmup: Int, samples: Int, seed: Int,
             device: Bool) raises -> Outputs:
    """One request as the MCMC door writes it for a UserModel (bayes/usermodel_hooks.patch), with every sampler
    setting of bayes/checks/sampler_checks.mojo `run_case`, on the host or the device column."""
    var depth = 8 if algo == ALGO_NUTS else 0
    var a = Int(plan.unsafe_ptr())
    var q = McmcRequest()
    q.plan[PL_ALGO] = Int64(algo)
    q.plan[PL_KIND] = Int64(MODEL_USER)
    q.plan[PL_N] = Int64(len(plan))
    q.plan[PL_P] = Int64(d)
    q.plan[PL_D] = Int64(d)
    q.plan[PL_INTERCEPT] = Int64(0)
    q.plan[PL_S0] = word_of(Float32(2.5))
    q.plan[PL_S1] = word_of(Float32(5.0))
    q.plan[PL_S2] = word_of(Float32(5.0))
    q.plan[PL_CHAINS] = Int64(chains)
    q.plan[PL_WARMUP] = Int64(warmup)
    q.plan[PL_SAMPLES] = Int64(samples)
    q.plan[PL_THIN] = Int64(1)
    q.plan[PL_KEPT] = Int64(samples)
    q.plan[PL_SEED_LO] = Int64(seed & 0xFFFFFFFF)
    q.plan[PL_SEED_HI] = Int64(0)
    q.plan[PL_EPS0] = word_of(Float32(1.0))
    q.plan[PL_ADAPT_STEP] = Int64(0) if algo == ALGO_RWM else Int64(1)
    q.plan[PL_ADAPT_MASS] = Int64(0) if algo == ALGO_RWM else Int64(1)
    q.plan[PL_TARGET] = word_of(Float32(0.8))
    q.plan[PL_DEPTH] = Int64(depth)
    q.plan[PL_NSTEPS] = Int64(10) if algo == ALGO_HMC else Int64(0)
    q.plan[PL_TRAJ] = word_of(Float32(6.283185307179586))
    q.plan[PL_SCALE] = word_of(Float32(0.8))
    q.plan[PL_HAS_INIT] = Int64(0)
    q.plan[PL_STRIDE] = Int64(workspace_stride(d, depth) + user_scratch_words(a))
    q.a = a
    q.b = a
    var res = Outputs()
    var draws = chains * samples
    for t in range(MODEL_MAX_SITES):
        var size = user_site_size(a, t)
        res.sites.append(List[Float32](length=max(draws * size, 1), fill=Float32(0.0)))
        q.site[t] = Int(res.sites[t].unsafe_ptr()) if size > 0 else 0
        q.size[t] = size
    for f in range(EF_COUNT):
        res.ef.append(List[Float32](length=draws, fill=Float32(0.0)))
        q.ef[f] = Int(res.ef[f].unsafe_ptr())
    for f in range(EI_COUNT):
        res.ei.append(List[Int64](length=draws, fill=Int64(0)))
        q.ei[f] = Int(res.ei[f].unsafe_ptr())
    res.pos = List[Float32](length=chains * d, fill=Float32(0.0))
    res.step = List[Float32](length=chains, fill=Float32(0.0))
    res.invm = List[Float32](length=chains * d, fill=Float32(0.0))
    q.out_pos = Int(res.pos.unsafe_ptr())
    q.out_step = Int(res.step.unsafe_ptr())
    q.out_invm = Int(res.invm.unsafe_ptr())
    var words = q.write()
    if device:
        # A runtime `if` still instantiates run_device's kernels; the host build has no GPU target.
        comptime if CPU_COLUMN_BUILD:
            raise Error("bayes user-model check: the device column is not built on the host column")
        else:
            run_device(words.address(), words.count())
    else:
        run_host(words.address(), words.count())
    _ = words^
    _ = len(plan)
    return res^


def check_user_equals_mvn() raises:
    var loc: List[Float32] = [0.5, -1.0]
    var eye: List[Float32] = [1.0, 0.0, 0.0, 1.0]
    var r = gauss_record()
    var plan = um_lower_record(r.xi, r.xf, loc, "gauss")
    var algos: List[Int] = [ALGO_NUTS, ALGO_HMC, ALGO_RWM]
    for k in range(3):
        var algo = algos[k]
        var warmup = 0 if algo == ALGO_RWM else 40
        var mvn = run_case(algo, MODEL_MVN, loc, eye, 0, 2, False, 3, warmup, 24, 20261201 + k, False)
        var user = run_user(algo, plan, 2, 3, warmup, 24, 20261201 + k, False)
        same_outputs(user, mvn, "user model = built-in MVN, algorithm " + String(algo))
        comptime if not CPU_COLUMN_BUILD:
            var dev = run_user(algo, plan, 2, 3, warmup, 24, 20261201 + k, True)
            same_outputs(dev, user, "user model, device column = host column, algorithm " + String(algo))
    require(len(plan) > 0, "the plan is alive to the end")


def run_checks() raises:
    check_user_equals_mvn()
    print("bayes user model: all checks passed")
