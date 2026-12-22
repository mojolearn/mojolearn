#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Oracle fixtures of the training family (lane oracle-G2, 2026-12-04): the learning-rate schedules (`StepLR`,
`ExponentialLR`, `OneCycleLR`, `training.ConstantLR`, `training.WarmupLinearLR`, `training.WarmupCosineLR`), the
optimizers `SGD`, `Adam`, `AdamW`, `clip_grad_norm_`, `cross_entropy`, and the training primitives
`training.linear_forward` / `linear_backward`, `rms_norm_forward` / `rms_norm_backward`, `embedding_forward` /
`embedding_backward`, `accumulate_grads` and `chunked_lm_head_loss`.

    python3 -I tools/oracle/gen_training.py [--write] [--jobs N]

Without --write it reports which files under checks/oracle_fixtures/training/ differ from what it would write (exit 1
when any does); with --write it rewrites them. Run it with an environment holding torch 2.15 (CPU) and mpmath: torch
is called here, offline, ONCE per regeneration; nothing here is imported by a test or by the product.

References. torch (the version on each file's `reference` line): `torch.optim.lr_scheduler.StepLR` / `ExponentialLR` /
`OneCycleLR` stepped on a dummy optimizer, `torch.optim.SGD` / `Adam` / `AdamW` (foreach=False) in float32,
`torch.nn.utils.clip_grad_norm_`, `torch.nn.functional.cross_entropy` / `linear` / `rms_norm` / `embedding` in
float64 with autograd for the backward passes. The three warmup schedules have no torch class of the same meaning
(torch's ConstantLR is a factor held for total_iters): their expectation is the docstring's closed form evaluated in
mpmath at 50 digits, and the generator checks it against torch's LinearLR (warmup: start_factor 1/w over w - 1
steps) and CosineAnnealingLR (the decay) closed forms. `accumulate_grads` is the float64 sum of the microbatches.

The fixture's words are this family's (checks/native_tests/oracle_training.mojo maps them onto the native calls):
- schedules, op TRAIN_OP_SCHEDULE: KIND 0 ConstantLR, 1 WarmupLinearLR, 2 WarmupCosineLR, 3 StepLR, 4 ExponentialLR,
  5 OneCycleLR; T0 (the first one-based step) and `items` (the steps evaluated); WARMUP, TOTAL (-1: None),
  STEP_SIZE, LINEAR, THREE; floats PEAK, LOW, BASE, GAMMA, MAX_LR, PCT, DIV, FDIV.
- optimizers, op TRAIN_OP_STEP: KIND 0 SGD, 1 Adam, 2 AdamW; NESTEROV, MAXIMIZE, STEPS; floats LR, BETA1, BETA2, EPS,
  WD, MOMENTUM, DAMPENING, MAX_NORM (<= 0: no clip). Inputs: 0 the tensor sizes (small integers as float32), 1 the
  initial parameters (flat, registry order), 2 the STEPS gradients (step-major). Outputs: the final parameters, the
  first state (SGD's momentum buffer, Adam's exp_avg), the second (exp_avg_sq), the pre-clip norm of every step.
- clip_grad_norm_, op TRAIN_OP_CLIP: float MAX_NORM; inputs 0 sizes, 1 gradients; outputs the total norm, the
  clipped gradients.
- cross_entropy, op TRAIN_OP_CE: N, V, IGNORE, REDUCTION (0 none, 1 sum, 2 mean), NUM_ITEMS (0: None), GRAD; float
  SMOOTH; inputs 0 logits (N*V), 1 targets (integers as float32); outputs loss, per-row losses, dlogits.
- primitives: TRAIN_OP_LINEAR_FWD / _BWD (M, N, K), TRAIN_OP_RMS_FWD / _BWD (M, D; float EPS), TRAIN_OP_EMB_FWD /
  _BWD (N, V, D; ids as float32 integers), TRAIN_OP_ACCUMULATE (N, A, TOKENS: -1 None), TRAIN_OP_LM_HEAD (ROWS, V, D).
"""
import math
import os
import pathlib
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import mpmath
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from oracle_fixture import Fixture, f32, main_args, write_family  # noqa: E402

FAMILY = "training"
SEED = 20261204
REGEN = "python3 -I tools/oracle/gen_training.py --write"
TORCH = f"torch {torch.__version__.split('+')[0]}"
F32_TINY = float(np.finfo(np.float32).tiny)
#: half a float32 ulp, relative: a schedule value is the float32 nearest the exact closed form
HALF_ULP = 2.0 ** -24 * (1 + 1e-9)

torch.set_num_threads(1)
mpmath.mp.dps = 50


def fx(name, reference, call):
    return Fixture(FAMILY, "mojolearn." + name, reference, call, REGEN)


def rng(tag):
    return np.random.default_rng([SEED, sum(map(ord, tag))])


# ------------------------------------------------------------------------------------------------- schedules

SCHED_WHY = ("the value is the float32 nearest the exact closed form (the docstring's contract): within half a float32"
             " ulp of the reference's float64 value")
FLUSH_WHY = (SCHED_WHY + "; values below float32's smallest normal are flushed to +0.0 (documented), hence the atol of"
             " the smallest normal")


def torch_lrs(make, n, base=1.0):
    """lr before the first scheduler.step() and after each of the next n - 1 (one-based t = 1 .. n), the dummy
    optimizer's lr being `base`."""
    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.SGD([p], lr=base)
    out = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            sched = make(opt)
            out.append(opt.param_groups[0]["lr"])
            for _ in range(n - 1):
                opt.step()
                sched.step()
                out.append(opt.param_groups[0]["lr"])
        except ZeroDivisionError:
            # torch's OneCycleLR divides by a zero-length phase; the caller says what stands in for it
            pass
    return np.array(out, dtype=np.float64)


def sched_case(fix, name, kind, t0, want, why=SCHED_WHY, atol=0.0, **words):
    c = fix.case(name).op("TRAIN_OP_SCHEDULE").word("KIND", kind).word("T0", t0).items(len(want))
    for k, v in words.items():
        if isinstance(v, float):
            c.float(k, v)
        else:
            c.word(k, v)
    c.output(want, 1, HALF_ULP, atol).why(why)
    return c


def sched_refuse(fix, name, kind, t0, n, text, **words):
    c = fix.case(name).op("TRAIN_OP_SCHEDULE").word("KIND", kind).word("T0", t0).items(n)
    for k, v in words.items():
        if isinstance(v, float):
            c.float(k, v)
        else:
            c.word(k, v)
    c.outslot(n, 1).refuse(text)


def gen_steplr():
    fix = fx("StepLR", f"{TORCH} torch.optim.lr_scheduler.StepLR(optimizer, step_size, gamma) stepped on a dummy"
             " SGD optimizer whose lr is base_lr (param_groups[0]['lr'] after t - 1 scheduler steps)",
             "mojolearn.StepLR(base_lr, step_size, gamma).lr_at(t) for t in a window")
    for name, base, step, gamma, n, t0 in [("base", 0.1, 30, 0.1, 100, 1), ("step1", 0.5, 1, 0.5, 60, 1),
                                           ("gamma_above_one", 1e-3, 7, 1.5, 50, 1), ("gamma_zero", 0.2, 3, 0.0, 10, 1),
                                           ("window_late", 0.05, 4, 0.9, 30, 171)]:
        lrs = torch_lrs(lambda o: torch.optim.lr_scheduler.StepLR(o, step_size=step, gamma=gamma), t0 + n - 1,
                        base)
        sched_case(fix, name, 3, t0, lrs[t0 - 1:], BASE=base, STEP_SIZE=step, GAMMA=gamma)
    lrs = torch_lrs(lambda o: torch.optim.lr_scheduler.StepLR(o, step_size=1, gamma=0.1), 45, 0.1)
    sched_case(fix, "underflow_flushes", 3, 1, lrs, FLUSH_WHY, F32_TINY, BASE=0.1, STEP_SIZE=1, GAMMA=0.1)
    sched_refuse(fix, "step_zero", 3, 1, 1, "step_size must be >= 1", BASE=0.1, STEP_SIZE=0, GAMMA=0.1)
    sched_refuse(fix, "negative_gamma", 3, 1, 1, "gamma must be finite and >= 0", BASE=0.1, STEP_SIZE=2, GAMMA=-0.5)
    sched_refuse(fix, "t_zero", 3, 0, 1, "ONE-BASED", BASE=0.1, STEP_SIZE=2, GAMMA=0.5)
    sched_refuse(fix, "overflow", 3, 1, 400, "overflows float32", BASE=1.0, STEP_SIZE=1, GAMMA=2.0)
    return fix


def gen_exponentiallr():
    fix = fx("ExponentialLR", f"{TORCH} torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma) stepped on a dummy"
             " SGD optimizer whose lr is base_lr", "mojolearn.ExponentialLR(base_lr, gamma).lr_at(t)")
    for name, base, gamma, n, t0 in [("base", 0.01, 0.95, 120, 1), ("gamma_one", 3e-4, 1.0, 20, 1),
                                     ("growth", 1e-6, 1.07, 80, 1), ("window_late", 0.1, 0.999, 40, 961)]:
        lrs = torch_lrs(lambda o: torch.optim.lr_scheduler.ExponentialLR(o, gamma=gamma), t0 + n - 1, base)
        sched_case(fix, name, 4, t0, lrs[t0 - 1:], BASE=base, GAMMA=gamma)
    sched_refuse(fix, "nan_base", 4, 1, 1, "base_lr must be finite and >= 0", BASE=float("nan"), GAMMA=0.5)
    return fix


def onecycle_formula(max_lr, total, pct, anneal, div, fdiv, three, step):
    """torch 2.15 OneCycleLR.get_lr transcribed (float64), with one difference: a phase of zero length gives its end
    rate where torch divides by zero (ZeroDivisionError at pct_start = 1.0, or a three-phase cycle of two steps)."""
    init = max_lr / div
    low = init / fdiv
    if three:
        phases = [(pct * total - 1, init, max_lr), (2 * pct * total - 2, max_lr, init), (total - 1, init, low)]
    else:
        phases = [(pct * total - 1, init, max_lr), (total - 1, max_lr, low)]
    start = 0.0
    for i, (end, a, b) in enumerate(phases):
        if step <= end or i == len(phases) - 1:
            if end == start:
                return b
            p = (step - start) / (end - start)
            if anneal == "cos":
                return b + (a - b) / 2.0 * (math.cos(math.pi * p) + 1)
            return (b - a) * p + a
        start = end
    raise AssertionError


def onecycle_ref(max_lr, total, pct, anneal, div, fdiv, three):
    """The schedule at t = 1 .. total + 1: torch's values where torch computes them (the transcription must agree
    with them), the transcription's where torch divides by zero."""
    want = np.array([onecycle_formula(max_lr, total, pct, anneal, div, fdiv, three, t - 1)
                     for t in range(1, total + 2)])

    def make(o):
        return torch.optim.lr_scheduler.OneCycleLR(o, max_lr=max_lr, total_steps=total, pct_start=pct,
                                                   anneal_strategy=anneal, div_factor=div,
                                                   final_div_factor=fdiv, three_phase=three, cycle_momentum=False)
    done = 0
    lrs = torch_lrs(make, total + 1)
    for k, v in enumerate(lrs):
        assert abs(v - want[k]) <= 1e-15 * abs(want[k]), (k, v, want[k])
        done += 1
    return want, done == len(want)


def gen_onecyclelr():
    fix = fx("OneCycleLR", f"{TORCH} torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr, total_steps, pct_start,"
             " anneal_strategy, div_factor, final_div_factor, three_phase, cycle_momentum=False) stepped on a dummy"
             " SGD optimizer (t - 1 scheduler steps; t up to total_steps + 1, as torch allows)",
             "mojolearn.OneCycleLR(max_lr, total_steps, pct_start, anneal_strategy, div_factor, final_div_factor,"
             " three_phase).lr_values(n)")
    rows = [("cos", 0.01, 100, 0.3, "cos", 25.0, 1e4, False), ("linear", 0.1, 60, 0.25, "linear", 10.0, 100.0, False),
            ("three_phase_cos", 0.05, 80, 0.3, "cos", 25.0, 1e4, True),
            ("three_phase_linear", 1.0, 41, 0.4, "linear", 4.0, 16.0, True),
            ("pct_zero", 0.02, 30, 0.0, "cos", 25.0, 1e4, False),
            ("pct_one", 0.02, 30, 1.0, "linear", 25.0, 1e4, False),
            ("total_one", 0.3, 1, 0.3, "cos", 25.0, 1e4, False),
            ("total_two_three_phase", 0.3, 2, 0.5, "cos", 3.0, 7.0, True),
            ("odd_pct", 3e-4, 997, 0.137, "cos", 13.0, 1e3, False)]
    for name, mx, total, pct, anneal, div, fdiv, three in rows:
        lrs, torch_all = onecycle_ref(mx, total, pct, anneal, div, fdiv, three)
        n = min(len(lrs), 160)
        t0 = len(lrs) - n + 1 if total > 500 else 1
        why = SCHED_WHY if torch_all else (SCHED_WHY + "; DELIBERATE DIFFERENCE: torch raises ZeroDivisionError on a"
                                           " zero-length phase, mojolearn gives that phase's end rate")
        sched_case(fix, name, 5, t0, lrs[t0 - 1:t0 - 1 + n], why, MAX_LR=mx, TOTAL=total, PCT=pct,
                   LINEAR=int(anneal == "linear"), DIV=div, FDIV=fdiv, THREE=int(three))
    sched_refuse(fix, "beyond_total", 5, 102, 1, "beyond total_steps", MAX_LR=0.01, TOTAL=100, PCT=0.3, LINEAR=0,
                 DIV=25.0, FDIV=1e4, THREE=0)
    sched_refuse(fix, "pct_out_of_range", 5, 1, 1, "pct_start must lie in [0, 1]", MAX_LR=0.01, TOTAL=10, PCT=1.5,
                 LINEAR=0, DIV=25.0, FDIV=1e4, THREE=0)
    sched_refuse(fix, "zero_total", 5, 1, 1, "total_steps must be >= 1", MAX_LR=0.01, TOTAL=0, PCT=0.3, LINEAR=0,
                 DIV=25.0, FDIV=1e4, THREE=0)
    sched_refuse(fix, "zero_div", 5, 1, 1, "division factors must be nonzero", MAX_LR=0.01, TOTAL=10, PCT=0.3,
                 LINEAR=0, DIV=0.0, FDIV=1e4, THREE=0)
    return fix


def warmup_exact(kind, peak, low, w, total, t):
    """The docstring's closed form at one-based step t (peak and low are the float32-rounded settings)."""
    peak, low = mpmath.mpf(peak), mpmath.mpf(low)
    if t <= w:
        return peak * t / w
    if total is None:
        return peak
    if t >= total:
        return low
    p = mpmath.mpf(t - w) / (total - w)
    if kind == 1:
        return peak + (low - peak) * p
    if kind == 2:
        return low + (peak - low) * (1 + mpmath.cos(mpmath.pi * p)) / 2
    return peak


def torch_crosscheck(kind, peak, low, w, total, want):
    """torch's LinearLR (warmup) and CosineAnnealingLR (cosine decay) closed forms agree with the expectation."""
    for t, v in enumerate(want, start=1):
        if 1 <= t <= w and w > 1:
            ref = peak * (1.0 / w + (1 - 1.0 / w) * (t - 1) / (w - 1))
        elif kind == 2 and total is not None and w < t < total:
            ref = low + (peak - low) * (1 + math.cos(math.pi * (t - w) / (total - w))) / 2
        else:
            continue
        assert abs(ref - v) <= 1e-12 * max(abs(v), 1e-30), (kind, t, ref, v)


def gen_warmup(kind, name):
    cls = {0: "ConstantLR", 1: "WarmupLinearLR", 2: "WarmupCosineLR"}[kind]
    fix = fx("training." + cls, "closed form of the docstring in mpmath (50 digits), cross-checked against "
             f"{TORCH} torch.optim.lr_scheduler.LinearLR (warmup) and CosineAnnealingLR (cosine decay) closed forms;"
             + (" torch's same-named ConstantLR is another schedule (a factor held for total_iters)" if kind == 0
                else ""),
             f"mojolearn.training.{cls}(peak_lr, warmup_steps, total_steps, min_lr).lr_at(t) for t in a window")
    rows = {0: [("no_warmup", 1e-3, 0, None, 0.0, 12), ("warmup", 1e-3, 10, None, 0.0, 25),
                ("warmup_one", 0.37, 1, None, 0.0, 5), ("total_ignored", 2e-4, 3, 7, 1e-5, 12)],
            1: [("decay", 1e-3, 5, 50, 1e-5, 60), ("no_warmup", 0.1, 0, 33, 0.0, 40),
                ("no_total", 3e-4, 8, None, 0.0, 20), ("total_is_warmup", 0.01, 6, 6, 1e-3, 10),
                ("min_above_peak", 1e-4, 2, 12, 5e-4, 15)],
            2: [("decay", 3e-4, 10, 100, 3e-5, 110), ("no_warmup", 0.5, 0, 7, 0.0, 9),
                ("no_total", 1e-3, 4, None, 0.0, 10), ("long", 6e-4, 200, 1000, 6e-5, 150)]}[kind]
    for case, peak, w, total, low, n in rows:
        peak32, low32 = float(np.float32(peak)), float(np.float32(low)) if kind != 0 else 0.0
        tot = None if kind == 0 else total
        t0 = 1 if case != "long" else 121
        want = np.array([float(warmup_exact(kind, peak32, low32, w, tot, t)) for t in range(t0, t0 + n)])
        if t0 == 1:
            torch_crosscheck(kind, peak32, low32, w, tot, want)
        sched_case(fix, case, kind, t0, want, PEAK=peak, LOW=low, WARMUP=w, TOTAL=-1 if total is None else total)
    sched_refuse(fix, "negative_peak", kind, 1, 1, "peak_lr must be finite and >= 0", PEAK=-1e-3, LOW=0.0, WARMUP=0,
                 TOTAL=-1)
    sched_refuse(fix, "t_zero", kind, 0, 1, "ONE-BASED", PEAK=1e-3, LOW=0.0, WARMUP=0, TOTAL=-1)
    if kind != 0:
        sched_refuse(fix, "total_below_warmup", kind, 1, 1, "total_steps must be >= max(1, warmup_steps)", PEAK=1e-3,
                     LOW=0.0, WARMUP=10, TOTAL=5)
    return fix


def gen_constantlr():
    return gen_warmup(0, "constant")


def gen_warmuplinearlr():
    return gen_warmup(1, "linear")


def gen_warmupcosinelr():
    return gen_warmup(2, "cosine")


# ------------------------------------------------------------------------------------------------- optimizers

def flat(ts):
    return np.concatenate([t.detach().numpy().ravel() for t in ts]).astype(np.float64)


def torch_steps(kind, sizes, p0, grads, steps, lr, betas, eps, wd, momentum, dampening, nesterov, maximize, max_norm):
    """The torch run in float32; returns final params, state 1, state 2 and the per-step pre-clip norms."""
    params, at = [], 0
    for s in sizes:
        params.append(torch.nn.Parameter(torch.tensor(p0[at:at + s], dtype=torch.float32)))
        at += s
    if kind == 0:
        opt = torch.optim.SGD(params, lr=lr, momentum=momentum, dampening=dampening, weight_decay=wd,
                              nesterov=nesterov, maximize=maximize, foreach=False)
    elif kind == 1:
        opt = torch.optim.Adam(params, lr=lr, betas=betas, eps=eps, weight_decay=wd, maximize=maximize,
                               foreach=False)
    else:
        opt = torch.optim.AdamW(params, lr=lr, betas=betas, eps=eps, weight_decay=wd, maximize=maximize,
                                foreach=False)
    n = sum(sizes)
    norms = []
    for k in range(steps):
        g = grads[k * n:(k + 1) * n]
        at = 0
        for p, s in zip(params, sizes):
            p.grad = torch.tensor(g[at:at + s], dtype=torch.float32)
            at += s
        if max_norm > 0:
            norms.append(float(torch.nn.utils.clip_grad_norm_(params, max_norm, foreach=False)))
        opt.step()
    if kind == 0:
        s1 = flat([opt.state[p]["momentum_buffer"] for p in params]) if momentum != 0 else None
        s2 = None
    else:
        s1 = flat([opt.state[p]["exp_avg"] for p in params])
        s2 = flat([opt.state[p]["exp_avg_sq"] for p in params])
    return flat(params), s1, s2, norms


def gen_optimizer(kind):
    cls = ["SGD", "Adam", "AdamW"][kind]
    fix = fx(cls, f"{TORCH} torch.optim.{cls}(params, ..., foreach=False) in float32, after "
             "torch.nn.utils.clip_grad_norm_(params, max_norm, foreach=False) when max_norm is set; the state is "
             + ("opt.state[p]['momentum_buffer']" if kind == 0 else "opt.state[p]['exp_avg'] and ['exp_avg_sq']"),
             f"mojolearn.{cls}(params, ...); opt.step(grads, max_norm) STEPS times; params, "
             + ("the momentum buffer" if kind == 0 else "opt.exp_avg, opt.exp_avg_sq") + " and the returned norms")
    r = rng(cls)
    if kind == 0:
        rows = [("plain", [7, 5], 3, dict(lr=0.05)),
                ("momentum", [6, 4, 3], 4, dict(lr=0.02, momentum=0.9)),
                ("momentum_dampening_wd", [9], 5, dict(lr=0.03, momentum=0.8, dampening=0.25, wd=0.01)),
                ("nesterov", [5, 5], 4, dict(lr=0.01, momentum=0.9, nesterov=True, wd=1e-3)),
                ("maximize", [8], 3, dict(lr=0.1, momentum=0.5, maximize=True)),
                ("clip", [10, 6], 3, dict(lr=0.05, momentum=0.9, max_norm=0.5)),
                ("clip_not_reached", [4, 4], 2, dict(lr=0.05, max_norm=1e3)),
                ("one_element", [1], 3, dict(lr=0.5, momentum=0.9)),
                ("large_scale", [6], 2, dict(lr=1e-3, momentum=0.9, scale=1e15))]
    else:
        wd = 0.01 if kind == 2 else 0.0
        rows = [("default", [7, 5], 5, dict(lr=1e-3, wd=wd)),
                ("weight_decay", [6, 4, 3], 4, dict(lr=1e-2, wd=0.1)),
                ("betas_eps", [9], 6, dict(lr=5e-3, betas=(0.5, 0.75), eps=1e-6, wd=wd)),
                ("maximize", [8], 3, dict(lr=1e-2, maximize=True, wd=wd)),
                ("clip", [10, 6], 3, dict(lr=1e-2, max_norm=0.5, wd=wd)),
                ("zero_grad", [5], 2, dict(lr=1e-2, zero=True, wd=wd)),
                ("one_element", [1], 4, dict(lr=0.1, wd=wd)),
                ("beta_zero", [6], 3, dict(lr=1e-2, betas=(0.0, 0.0), wd=wd)),
                ("large_scale", [6], 2, dict(lr=1e-3, scale=1e15, wd=wd))]
    for name, sizes, steps, o in rows:
        n = sum(sizes)
        scale = o.get("scale", 1.0)
        p0 = f32(r.normal(0, 1, n))
        grads = f32(np.zeros(steps * n) if o.get("zero") else r.normal(0, scale, steps * n))
        lr, betas, eps = o["lr"], o.get("betas", (0.9, 0.999)), o.get("eps", 1e-8)
        wdv, mom, damp = o.get("wd", 0.0), o.get("momentum", 0.0), o.get("dampening", 0.0)
        nest, maxi, max_norm = o.get("nesterov", False), o.get("maximize", False), o.get("max_norm", 0.0)
        pf, s1, s2, norms = torch_steps(kind, sizes, p0, grads, steps, lr, betas, eps, wdv, mom, damp, nest, maxi,
                                        max_norm)
        c = fix.case(name).op("TRAIN_OP_STEP").word("KIND", kind).word("NESTEROV", int(nest))
        c.word("MAXIMIZE", int(maxi)).word("STEPS", steps).items(n)
        c.float("LR", lr).float("BETA1", betas[0]).float("BETA2", betas[1]).float("EPS", eps).float("WD", wdv)
        c.float("MOMENTUM", mom).float("DAMPENING", damp).float("MAX_NORM", max_norm)
        c.input(sizes, 0).input(p0, 0).input(grads, 0)
        pmag = float(np.max(np.abs(p0))) + 1.0
        if kind == 0:
            gmag = float(np.max(np.abs(grads))) or 1.0
            c.output(pf, 1, 1e-6, 4e-7 * steps * (pmag + lr * gmag / (1 - mom)))
            if s1 is None:
                c.outslot(n, 1)
            else:
                c.output(s1, 1, 1e-6, 4e-7 * steps * gmag / (1 - mom))
            c.outslot(n, 1)
            why = ("float32 on both sides, the same operations; one fused multiply-add per update where torch rounds"
                   " twice: within 4e-7 of the magnitudes per step")
        else:
            gmag = float(np.max(np.abs(grads))) or 1.0
            c.output(pf, 1, 1e-6, 6e-5 * steps * lr + 4e-7 * steps * pmag)
            c.output(s1, 1, 2e-6, 1e-6 * gmag)
            c.output(s2, 1, 3e-5, 1e-6 * gmag * gmag)
            why = ("documented: the bias corrections and 1 - beta are float32 here and float64 in torch (1 - beta2 at"
                   " 0.999 differs by 1.3e-5 relative), so exp_avg_sq within rtol 3e-5 and every step's update within"
                   " 6e-5 of lr; exp_avg within rtol 2e-6")
        if max_norm > 0:
            c.output(norms, 1, 2e-6, 0.0)
            why += "; the pre-clip norm (per tensor, then of the norms, as torch) within rtol 2e-6"
        else:
            c.outslot(steps, 1)
        c.why(why)
    # refusals
    c = fix.case("nonfinite_grad").op("TRAIN_OP_STEP").word("KIND", kind).word("NESTEROV", 0).word("MAXIMIZE", 0)
    c.word("STEPS", 1).items(3).float("LR", 1e-2).float("BETA1", 0.9).float("BETA2", 0.999).float("EPS", 1e-8)
    c.float("WD", 0.0).float("MOMENTUM", 0.0).float("DAMPENING", 0.0).float("MAX_NORM", 0.0)
    c.input([3], 0).input([1.0, 2.0, 3.0], 0).input([0.5, float("nan"), 1.0], 0)
    c.outslot(3, 1).outslot(3, 1).outslot(3, 1).outslot(1, 1).refuse("input.grad")
    if kind != 0:
        c = fix.case("beta_one").op("TRAIN_OP_STEP").word("KIND", kind).word("NESTEROV", 0).word("MAXIMIZE", 0)
        c.word("STEPS", 1).items(2).float("LR", 1e-2).float("BETA1", 1.0).float("BETA2", 0.999).float("EPS", 1e-8)
        c.float("WD", 0.0).float("MOMENTUM", 0.0).float("DAMPENING", 0.0).float("MAX_NORM", 0.0)
        c.input([2], 0).input([1.0, 2.0], 0).input([0.5, 1.0], 0)
        c.outslot(2, 1).outslot(2, 1).outslot(2, 1).outslot(1, 1).refuse("beta1 must be in [0, 1)")
    return fix


def gen_sgd():
    return gen_optimizer(0)


def gen_adam():
    return gen_optimizer(1)


def gen_adamw():
    return gen_optimizer(2)


def gen_clip():
    fix = fx("clip_grad_norm_", f"{TORCH} torch.nn.utils.clip_grad_norm_(tensors, max_norm, norm_type=2.0,"
             " foreach=False) in float32 (a norm per tensor, then the norm of the norms; coefficient max_norm /"
             " (total + 1e-6) clamped to 1)", "mojolearn.clip_grad_norm_(grads, max_norm)")
    r = rng("clip")
    rows = [("scaled", [12, 7, 3], 1.0, 1.0), ("not_reached", [5, 5], 100.0, 1.0), ("one_tensor", [33], 0.25, 1.0),
            ("many_small", [1] * 17, 0.5, 1.0), ("zeros", [4, 3], 1.0, 0.0), ("tiny", [8], 1.0, 1e-15),
            ("large", [8, 2], 1.0, 1e15), ("max_norm_small", [6, 6], 1e-6, 1.0)]
    for name, sizes, max_norm, scale in rows:
        n = sum(sizes)
        g = f32(r.normal(0, 1, n) * scale)
        ts, at = [], 0
        for s in sizes:
            ts.append(torch.tensor(g[at:at + s], dtype=torch.float32))
            at += s
        ps = [torch.nn.Parameter(torch.zeros(s)) for s in sizes]
        for p, t in zip(ps, ts):
            p.grad = t.clone()
        total = float(torch.nn.utils.clip_grad_norm_(ps, max_norm, foreach=False))
        c = fix.case(name).op("TRAIN_OP_CLIP").float("MAX_NORM", max_norm).items(n).input(sizes, 0).input(g, 0)
        c.output([total], 1, 2e-6, 0.0).output(flat([p.grad for p in ps]), 1, 3e-6, 0.0)
        c.why("float32 on both sides: the sums of squares fold in another order (rtol 2e-6 on the norm); the scaled"
              " gradient is one product by the coefficient (rtol 3e-6)")
    c = fix.case("max_norm_zero").op("TRAIN_OP_CLIP").float("MAX_NORM", 0.0).items(2).input([2], 0)
    c.input([1.0, 2.0], 0).outslot(1, 1).outslot(2, 1).refuse("max_norm must be > 0")
    c = fix.case("nonfinite").op("TRAIN_OP_CLIP").float("MAX_NORM", 1.0).items(2).input([2], 0)
    c.input([1.0, float("inf")], 0).outslot(1, 1).outslot(2, 1).refuse("infinity in")
    return fix


# ------------------------------------------------------------------------------------------------- the loss

def ce_reference(logits, targets, ignore, reduction, smooth, num_items, grad, weight=None):
    x = torch.tensor(logits, dtype=torch.float64, requires_grad=True)
    t = torch.tensor(targets, dtype=torch.int64)
    # lane w601a: torch's per-class weight= (the one body serves it on every column)
    w = None if weight is None else torch.tensor(np.asarray(weight, np.float64), dtype=torch.float64)
    if num_items:
        # Hugging Face's fixed_cross_entropy: a sum divided by num_items_in_batch
        loss = F.cross_entropy(x, t, weight=w, ignore_index=ignore, reduction="sum",
                               label_smoothing=smooth) / num_items
        rows = None
    else:
        loss = F.cross_entropy(x, t, weight=w, ignore_index=ignore, reduction=["none", "sum", "mean"][reduction],
                               label_smoothing=smooth)
        rows = F.cross_entropy(x.detach(), t, weight=w, ignore_index=ignore, reduction="none",
                               label_smoothing=smooth)
    dl = None
    if grad:
        loss.backward()
        dl = x.grad.numpy().ravel()
    if reduction == 0:
        return None, loss.detach().numpy(), None
    return float(loss), None if rows is None else rows.numpy(), dl


def gen_cross_entropy():
    fix = fx("cross_entropy", f"{TORCH} torch.nn.functional.cross_entropy(logits, targets, ignore_index, reduction,"
             " label_smoothing) in float64 with autograd for dlogits; with num_items, Hugging Face's"
             " fixed_cross_entropy (a 'sum' divided by num_items_in_batch), which the docstring names",
             "mojolearn.cross_entropy(input, target, weight, ignore_index=ignore_index, reduction=reduction,"
             " label_smoothing=label_smoothing, num_items=num_items, return_grad=return_grad)")
    r = rng("ce")
    rows = [("mean_grad", 16, 10, -100, 2, 0.0, 0, True, 1.0, 0),
            ("sum_grad", 9, 7, -100, 1, 0.0, 0, True, 1.0, 0),
            ("none_rows", 12, 5, -100, 0, 0.0, 0, False, 1.0, 0),
            ("ignored_rows", 10, 8, -100, 2, 0.0, 0, True, 1.0, 3),
            ("ignore_valid_class", 10, 6, 2, 2, 0.0, 0, True, 1.0, 0),
            ("smoothing_mean", 11, 9, -100, 2, 0.1, 0, True, 1.0, 2),
            ("smoothing_sum", 8, 4, -100, 1, 0.3, 0, True, 1.0, 0),
            ("smoothing_none", 6, 5, -100, 0, 0.2, 0, False, 1.0, 1),
            ("num_items_mean", 10, 6, -100, 2, 0.0, 25, True, 1.0, 2),
            ("one_row_one_class", 1, 1, -100, 2, 0.0, 0, True, 1.0, 0),
            ("one_row", 1, 13, -100, 2, 0.0, 0, True, 1.0, 0),
            ("large_logits", 6, 8, -100, 2, 0.0, 0, True, 1e4, 0),
            ("tiny_logits", 6, 8, -100, 2, 0.0, 0, True, 1e-15, 0),
            ("wide_vocab", 3, 600, -100, 2, 0.05, 0, True, 3.0, 0)]
    for name, n, v, ignore, red, smooth, num, grad, scale, n_ign in rows:
        logits = f32(r.normal(0, 1, (n, v)) * scale)
        targets = r.integers(0, v, n)
        if n_ign:
            targets[r.choice(n, n_ign, replace=False)] = ignore
        if name == "ignore_valid_class":
            targets[:3] = 2
        loss, rowv, dl = ce_reference(logits, targets, ignore, red, smooth, num, grad)
        c = fix.case(name).op("TRAIN_OP_CE").word("N", n).word("V", v).word("IGNORE", ignore).word("REDUCTION", red)
        c.word("NUM_ITEMS", num).word("GRAD", int(grad)).float("SMOOTH", smooth).items(n)
        c.input(logits, 0).input(targets.astype(np.float32), 0)
        mag = float(np.max(np.abs(logits))) + 1.0
        if red == 0:
            c.outslot(1, 1).output(rowv, 1, 2e-6, 4e-7 * mag)
        else:
            c.output([loss], 1, 2e-6, 4e-7 * mag)
            c.outslot(n, 1)
        if grad:
            c.output(dl, 1, 1e-5, 2e-7 / max(1, (n - n_ign)))
        else:
            c.outslot(n * v, 1)
        c.why("float32 softmax with a max shift against float64: the loss within 2e-6 relative plus 4e-7 of the"
              " logit magnitude (the shift and the log of the sum), dlogits within 1e-5 relative plus 2e-7 / count")
    # lane w601a: torch's per-class weight= on every column: the weighted mean over the kept targets' weights, its
    # sum and its per-row losses, each with ignored rows, the gradient pinned from torch's autograd
    for name, n, v, red, n_ign in [("weighted_mean", 8, 5, 2, 2), ("weighted_sum", 6, 4, 1, 1),
                                   ("weighted_none", 5, 3, 0, 1)]:
        logits = f32(r.normal(0, 1, (n, v)))
        targets = r.integers(0, v, n)
        targets[r.choice(n, n_ign, replace=False)] = -100
        weight = f32(r.uniform(0.25, 2.0, v))
        loss, rowv, dl = ce_reference(logits, targets, -100, red, 0.0, 0, red != 0, weight)
        c = fix.case(name).op("TRAIN_OP_CE").word("N", n).word("V", v).word("IGNORE", -100).word("REDUCTION", red)
        c.word("NUM_ITEMS", 0).word("GRAD", int(red != 0)).word("WEIGHTED", 1).float("SMOOTH", 0.0).items(n)
        c.input(logits, 0).input(targets.astype(np.float32), 0).input(weight, 0)
        mag = float(np.max(np.abs(logits))) + 1.0
        if red == 0:
            c.outslot(1, 1).output(rowv, 1, 2e-6, 4e-7 * mag)
            c.outslot(n * v, 1)
        else:
            c.output([loss], 1, 2e-6, 4e-7 * mag)
            c.outslot(n, 1)
            c.output(dl, 1, 1e-5, 2e-7 / max(1, (n - n_ign)))
        c.why("as the unweighted rows, the weights in [0.25, 2) (a float32 weight sum: the tolerance holds)")
    # lane w601a: torch's own values where the oracle refused before: a mean over no kept target is NaN with +0.0
    # gradients, a NaN logit gives a NaN loss and a NaN gradient row (the one body is torch's here)
    for name, targets, logits in [("all_ignored_mean", [-100, -100], [0.1, 0.2, 0.3, 0.4]),
                                  ("nonfinite_logit", [0, 1], [0.1, float("nan"), 0.3, 0.4])]:
        loss, _rows, dl = ce_reference(f32(np.array(logits).reshape(2, 2)), np.array(targets), -100, 2, 0.0, 0, True)
        c = fix.case(name).op("TRAIN_OP_CE").word("N", 2).word("V", 2).word("IGNORE", -100).word("REDUCTION", 2)
        c.word("NUM_ITEMS", 0).word("GRAD", 1).float("SMOOTH", 0.0).items(2)
        c.input(logits, 0).input(np.array(targets, np.float32), 0)
        c.output([loss], 1, 0.0, 0.0).outslot(2, 1).output(dl, 1, 1e-5, 1e-7)
        c.why("torch's values: NaN passes only against NaN; the finite cells within the rows' tolerance")
    for name, targets, logits, red, text in [
            ("target_out_of_range", [0, 3], [0.1, 0.2, 0.3, 0.4], 2, "nor ignore_index")]:
        c = fix.case(name).op("TRAIN_OP_CE").word("N", 2).word("V", 2).word("IGNORE", -100).word("REDUCTION", red)
        c.word("NUM_ITEMS", 0).word("GRAD", 1).float("SMOOTH", 0.0).items(2)
        c.input(logits, 0).input(np.array(targets, np.float32), 0).outslot(1, 1).outslot(2, 1).outslot(4, 1)
        c.refuse(text)
    # with num_items given an all-ignored batch is a sum of nothing divided by num_items, as Hugging Face's
    c = fix.case("all_ignored_num_items").op("TRAIN_OP_CE").word("N", 2).word("V", 2).word("IGNORE", -100)
    c.word("REDUCTION", 2).word("NUM_ITEMS", 4).word("GRAD", 1).float("SMOOTH", 0.0).items(2)
    c.input([0.1, 0.2, 0.3, 0.4], 0).input(np.array([-100, -100], np.float32), 0)
    c.output([0.0], 1, 0.0, 0.0).outslot(2, 1).output(np.zeros(4), 1, 0.0, 0.0)
    c.why("exact: no unignored row, the loss and every gradient cell are +0.0")
    return fix


# ------------------------------------------------------------------------------------------------- primitives

def gemm_atol(k, amag, bmag):
    return 2e-7 * k * amag * bmag


def gen_linear_forward():
    fix = fx("training.linear_forward", f"{TORCH} torch.nn.functional.linear(a, weight) (a @ weight.T) in float64",
             "mojolearn.training.linear_forward(a, weight)")
    r = rng("linf")
    for name, m, n, k, scale in [("rect", 7, 5, 9, 1.0), ("one", 1, 1, 1, 1.0), ("tall", 33, 2, 3, 1.0),
                                 ("deep", 3, 4, 300, 1.0), ("large", 4, 3, 5, 1e15), ("tiny", 4, 3, 5, 1e-15)]:
        a, w = f32(r.normal(0, scale, (m, k))), f32(r.normal(0, 1, (n, k)))
        want = F.linear(torch.tensor(a), torch.tensor(w)).numpy()
        c = fix.case(name).op("TRAIN_OP_LINEAR_FWD").word("M", m).word("N", n).word("K", k).items(m)
        c.input(a, 0).input(w, 0)
        c.output(want, 1, 1e-6, gemm_atol(k, np.max(np.abs(a)), np.max(np.abs(w))))
        c.why("a float32 dot product of K terms against float64: within 2e-7 K |a| |w| (the fold's rounding)")
    return fix


def gen_linear_backward():
    fix = fx("training.linear_backward", f"{TORCH} autograd of torch.nn.functional.linear(a, weight) in float64:"
             " da = dc @ weight, dweight = dc.T @ a", "mojolearn.training.linear_backward(dc, a, weight)")
    r = rng("linb")
    for name, m, n, k in [("rect", 7, 5, 9), ("one", 1, 1, 1), ("tall", 40, 3, 2), ("wide", 2, 50, 6)]:
        dc, a, w = f32(r.normal(0, 1, (m, n))), f32(r.normal(0, 1, (m, k))), f32(r.normal(0, 1, (n, k)))
        at, wt = torch.tensor(a, requires_grad=True), torch.tensor(w, requires_grad=True)
        F.linear(at, wt).backward(torch.tensor(dc))
        c = fix.case(name).op("TRAIN_OP_LINEAR_BWD").word("M", m).word("N", n).word("K", k).items(m)
        c.input(dc, 0).input(a, 0).input(w, 0)
        c.output(at.grad.numpy(), 1, 1e-6, gemm_atol(n, np.max(np.abs(dc)), np.max(np.abs(w))))
        c.output(wt.grad.numpy(), 1, 1e-6, gemm_atol(m, np.max(np.abs(dc)), np.max(np.abs(a))))
        c.why("float32 dot products of N (da) and M (dweight) terms against float64: within 2e-7 terms |x| |y|")
    return fix


def gen_rms_forward():
    fix = fx("training.rms_norm_forward", f"{TORCH} torch.nn.functional.rms_norm(x, (D,), weight, eps) in float64",
             "mojolearn.training.rms_norm_forward(x, weight, eps)")
    r = rng("rmsf")
    for name, m, d, eps, scale in [("base", 5, 8, 1e-6, 1.0), ("one", 1, 1, 1e-5, 1.0), ("wide", 3, 257, 1e-6, 1.0),
                                   ("eps_dominates", 4, 6, 1.0, 1e-3), ("large", 3, 7, 1e-6, 1e15),
                                   ("zero_row", 2, 5, 1e-6, 0.0)]:
        x, w = f32(r.normal(0, scale, (m, d))), f32(r.normal(1, 0.5, d))
        want = F.rms_norm(torch.tensor(x), (d,), torch.tensor(w), eps=float(np.float32(eps))).numpy()
        c = fix.case(name).op("TRAIN_OP_RMS_FWD").word("M", m).word("D", d).float("EPS", eps).items(m)
        c.input(x, 0).input(w, 0).output(want, 1, 4e-6, 1e-7 * float(np.max(np.abs(w))))
        c.why("float32 mean of squares, square root and products against float64: within 4e-6 relative")
    return fix


def gen_rms_backward():
    fix = fx("training.rms_norm_backward", f"{TORCH} autograd of torch.nn.functional.rms_norm(x, (D,), weight, eps)"
             " in float64", "mojolearn.training.rms_norm_backward(dy, x, weight, eps)")
    r = rng("rmsb")
    for name, m, d, eps in [("base", 5, 8, 1e-6), ("one_col", 3, 1, 1e-5), ("wide", 2, 130, 1e-6),
                            ("eps_large", 4, 6, 0.5)]:
        dy, x, w = f32(r.normal(0, 1, (m, d))), f32(r.normal(0, 1, (m, d))), f32(r.normal(1, 0.5, d))
        xt, wt = torch.tensor(x, requires_grad=True), torch.tensor(w, requires_grad=True)
        F.rms_norm(xt, (d,), wt, eps=float(np.float32(eps))).backward(torch.tensor(dy))
        c = fix.case(name).op("TRAIN_OP_RMS_BWD").word("M", m).word("D", d).float("EPS", eps).items(m)
        c.input(dy, 0).input(x, 0).input(w, 0)
        dmag = float(np.max(np.abs(dy)) * np.max(np.abs(w)))
        c.output(xt.grad.numpy(), 1, 2e-5, 4e-6 * dmag).output(wt.grad.numpy(), 1, 2e-5, 4e-6 * m)
        c.why("float32 row sums of D products and a cancellation against float64: within 2e-5 relative plus 4e-6"
              " of |dy| |w| (dx) or of the row count (dweight)")
    return fix


def gen_embedding_forward():
    fix = fx("training.embedding_forward", f"{TORCH} torch.nn.functional.embedding(ids, weight)",
             "mojolearn.training.embedding_forward(input, weight)")
    r = rng("embf")
    for name, n, v, d in [("base", 9, 6, 4), ("one", 1, 1, 1), ("repeats", 12, 3, 5)]:
        w = f32(r.normal(0, 1, (v, d)))
        ids = r.integers(0, v, n)
        c = fix.case(name).op("TRAIN_OP_EMB_FWD").word("N", n).word("V", v).word("D", d).items(n)
        c.input(w, 0).input(ids.astype(np.float32), 0)
        c.output(F.embedding(torch.tensor(ids), torch.tensor(w)).numpy(), 1, 0.0, 0.0)
        c.why("a gather: exact")
    c = fix.case("id_out_of_range").op("TRAIN_OP_EMB_FWD").word("N", 2).word("V", 3).word("D", 2).items(2)
    c.input(np.zeros(6), 0).input(np.array([1, 3], np.float32), 0).outslot(4, 1).refuse("embedding: id")
    return fix


def gen_embedding_backward():
    fix = fx("training.embedding_backward", f"{TORCH} autograd of torch.nn.functional.embedding(ids, weight) in"
             " float64 (rows of equal ids summed)", "mojolearn.training.embedding_backward(dy, ids, vocab)")
    r = rng("embb")
    for name, n, v, d in [("base", 9, 6, 4), ("one", 1, 1, 1), ("repeats", 40, 3, 5), ("unused_rows", 3, 10, 2)]:
        dy = f32(r.normal(0, 1, (n, d)))
        ids = r.integers(0, v, n)
        wt = torch.zeros((v, d), dtype=torch.float64, requires_grad=True)
        F.embedding(torch.tensor(ids), wt).backward(torch.tensor(dy))
        c = fix.case(name).op("TRAIN_OP_EMB_BWD").word("N", n).word("V", v).word("D", d).items(n)
        c.input(dy, 0).input(ids.astype(np.float32), 0)
        c.output(wt.grad.numpy(), 1, 1e-6, 2e-7 * n * float(np.max(np.abs(dy))))
        c.why("float32 sums of the rows sharing an id against float64: within 2e-7 n |dy|; untouched rows exact zero")
    return fix


def gen_accumulate():
    fix = fx("training.accumulate_grads", "the float64 sum of the microbatch gradients (the docstring's combination;"
             " torch accumulates .grad by +=, the same sum)", "mojolearn.training.accumulate_grads(microbatches,"
             " tokens)")
    r = rng("acc")
    for name, n, a, tokens in [("pair", 7, 2, -1), ("four", 5, 4, -1), ("eight", 3, 8, -1), ("one", 6, 1, -1),
                               ("aligned_tokens", 4, 2, 256)]:
        parts = f32(r.normal(0, 1, (a, n)))
        c = fix.case(name).op("TRAIN_OP_ACCUMULATE").word("N", n).word("A", a).word("TOKENS", tokens).items(n)
        c.input(parts, 0).output(parts.sum(axis=0), 1, 1e-6, 2e-7 * a * float(np.max(np.abs(parts))))
        c.why("a balanced float32 tree of A terms against float64: within 2e-7 A |g|")
    c = fix.case("not_power_of_two").op("TRAIN_OP_ACCUMULATE").word("N", 2).word("A", 3).word("TOKENS", -1).items(2)
    c.input(np.zeros(6), 0).outslot(2, 1).refuse("POWER OF TWO")
    return fix


def gen_lm_head():
    fix = fx("training.chunked_lm_head_loss", f"{TORCH} torch.nn.functional.cross_entropy(hidden @ weight.T,"
             " targets) (mean) in float64 with autograd for d_hidden and d_weight",
             "mojolearn.training.chunked_lm_head_loss(hidden, weight, targets, return_grad=True)")
    r = rng("lmh")
    for name, rows, v, d in [("base", 6, 11, 5), ("two_classes", 3, 2, 4), ("one_row", 1, 40, 8),
                             ("wide_vocab", 4, 700, 6)]:
        h, w = f32(r.normal(0, 1, (rows, d))), f32(r.normal(0, 0.5, (v, d)))
        t = r.integers(0, v, rows)
        ht, wt = torch.tensor(h, requires_grad=True), torch.tensor(w, requires_grad=True)
        loss = F.cross_entropy(ht @ wt.T, torch.tensor(t))
        loss.backward()
        c = fix.case(name).op("TRAIN_OP_LM_HEAD").word("ROWS", rows).word("V", v).word("D", d).items(rows)
        c.input(h, 0).input(w, 0).input(t.astype(np.float32), 0)
        c.output([float(loss)], 1, 2e-6, 4e-7 * d).output(ht.grad.numpy(), 1, 2e-5, 1e-6 / rows)
        c.output(wt.grad.numpy(), 1, 2e-5, 1e-6 / rows)
        c.why("float32 logits (D-term dots), softmax and gradient GEMMs against float64: loss within 2e-6 relative,"
              " gradients within 2e-5 relative plus 1e-6 / rows")
    return fix


BUILDERS = [gen_steplr, gen_exponentiallr, gen_onecyclelr, gen_constantlr, gen_warmuplinearlr, gen_warmupcosinelr,
            gen_sgd, gen_adam, gen_adamw, gen_clip, gen_cross_entropy, gen_linear_forward, gen_linear_backward,
            gen_rms_forward, gen_rms_backward, gen_embedding_forward, gen_embedding_backward, gen_accumulate,
            gen_lm_head]


def build(unit):
    return unit()


def main():
    argv = sys.argv[1:]
    jobs = os.cpu_count() or 1
    if "--jobs" in argv:
        k = argv.index("--jobs")
        jobs = int(argv[k + 1])
        del argv[k:k + 2]
    write = main_args(argv)
    # each endpoint's fixture is an independent unit: one process per unit across `jobs` workers
    with ProcessPoolExecutor(max_workers=max(1, jobs)) as pool:
        fixtures = list(pool.map(build, BUILDERS))
    differ = write_family(FAMILY, fixtures, write)
    sys.exit(1 if differ and not write else 0)


if __name__ == "__main__":
    main()
