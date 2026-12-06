#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Oracle fixtures of the sequence optimizers and layer norm (lane oracle-G2, 2026-12-04): `RMSprop`, `Adagrad`,
`Lion`, `Adamax`, `NAdam`, `Adafactor`, `LAMB`, `layer_norm_forward`, `layer_norm_backward` and `LayerNorm`.

    python3 -I tools/oracle/gen_sequence.py [--write] [--jobs N]

Without --write it reports which files under checks/oracle_fixtures/sequence/ differ from what it would write (exit 1
when any does); with --write it rewrites them. Run it with an environment holding torch 2.15 (CPU): torch is called
here, offline, ONCE per regeneration; nothing here is imported by a test or by the product.

References. torch (the version on each file's `reference` line): `torch.optim.RMSprop` / `Adagrad` / `Adamax` /
`NAdam` / `Adafactor` (foreach=False) in float32, `torch.nn.functional.layer_norm` in float64 with autograd. Lion and
LAMB have no torch class: Lion is the lion-pytorch statement of the update (the docstring's), LAMB timm's `Lamb.step`
(timm/optim/lamb.py), both transcribed below in torch float32 operations because neither package is in the reference
environment.

The fixture's words are this family's (checks/native_tests/oracle_sequence.mojo maps them onto the door's words):
- op SEQ_OP_OPT: KIND the door's optimizer index (0 RMSprop, 1 Adagrad, 2 Lion, 3 Adamax, 4 NAdam), STEPS, CENTERED,
  DECOUPLED; floats LR and the constructor's options ALPHA, EPS, WD, MOMENTUM, LR_DECAY, INIT_ACC, BETA1, BETA2,
  MOMENTUM_DECAY. Inputs: 0 the tensor sizes, 1 the initial parameters, 2 the STEPS gradients. Outputs: the final
  parameters, then the three state slots (RMSprop: momentum_buffer, square_avg, grad_avg; Adagrad: -, sum, -; Lion:
  exp_avg, -, -; Adamax: exp_avg, exp_inf, -; NAdam: exp_avg, exp_avg_sq, -).
- op SEQ_OP_ADAFACTOR: STEPS, MAXIMIZE; floats LR, BETA2_DECAY, EPS1 (< 0: None), EPS2, D, WD; inputs 0 the shapes as
  (rows, cols) pairs (cols 0: a vector), 1 parameters, 2 gradients; output the final parameters.
- op SEQ_OP_LAMB: STEPS, BIAS_CORRECTION, GRAD_AVERAGING, TRUST_CLIP, ALWAYS_ADAPT; floats LR, BETA1, BETA2, EPS, WD,
  MAX_NORM (< 0: None); inputs as SEQ_OP_OPT; outputs the parameters, exp_avg, exp_avg_sq.
- op SEQ_OP_LN: M, D, HAS_W, HAS_B, BWD; float EPS; inputs x, weight, bias, dy (a one-word placeholder when absent);
  outputs y (forward) or dx, dweight, dbias (backward).
"""
import os
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from oracle_fixture import Fixture, f32, main_args, write_family  # noqa: E402

FAMILY = "sequence"
SEED = 20261204
REGEN = "python3 -I tools/oracle/gen_sequence.py --write"
TORCH = f"torch {torch.__version__.split('+')[0]}"

torch.set_num_threads(1)


def fx(name, reference, call):
    return Fixture(FAMILY, "mojolearn." + name, reference, call, REGEN)


def rng(tag):
    return np.random.default_rng([SEED, sum(map(ord, tag))])


def tensors(flat, sizes):
    out, at = [], 0
    for s in sizes:
        out.append(torch.nn.Parameter(torch.tensor(flat[at:at + s], dtype=torch.float32)))
        at += s
    return out


def flat(ts, n=None):
    if ts is None:
        return None
    return np.concatenate([t.detach().numpy().ravel() for t in ts]).astype(np.float64)


def lion_step(params, state, lr, b1, b2, wd):
    """lion-pytorch's update, in torch float32."""
    with torch.no_grad():
        for p in params:
            m = state.setdefault(p, torch.zeros_like(p))
            p.mul_(1 - lr * wd)
            update = (m * b1).add(p.grad, alpha=1 - b1).sign_()
            p.add_(update, alpha=-lr)
            m.mul_(b2).add_(p.grad, alpha=1 - b2)


def run_torch(kind, sizes, p0, grads, steps, o):
    """The reference run in float32; returns (final params, [state slot 1, 2, 3] or None each, per-step |dp| max)."""
    params = tensors(p0, sizes)
    n = sum(sizes)
    lr = o["lr"]
    lion = {}
    if kind == 0:
        opt = torch.optim.RMSprop(params, lr=lr, alpha=o["alpha"], eps=o["eps"], weight_decay=o["wd"],
                                  momentum=o["momentum"], centered=o["centered"], foreach=False)
    elif kind == 1:
        opt = torch.optim.Adagrad(params, lr=lr, lr_decay=o["lr_decay"], weight_decay=o["wd"],
                                  initial_accumulator_value=o["init_acc"], eps=o["eps"], foreach=False)
    elif kind == 3:
        opt = torch.optim.Adamax(params, lr=lr, betas=(o["b1"], o["b2"]), eps=o["eps"], weight_decay=o["wd"],
                                 foreach=False)
    elif kind == 4:
        opt = torch.optim.NAdam(params, lr=lr, betas=(o["b1"], o["b2"]), eps=o["eps"], weight_decay=o["wd"],
                                momentum_decay=o["md"], decoupled_weight_decay=o["decoupled"], foreach=False)
    deltas = []
    for k in range(steps):
        before = flat(params)
        g = grads[k * n:(k + 1) * n]
        at = 0
        for p, s in zip(params, sizes):
            p.grad = torch.tensor(g[at:at + s], dtype=torch.float32)
            at += s
        if kind == 2:
            lion_step(params, lion, lr, o["b1"], o["b2"], o["wd"])
        else:
            opt.step()
        deltas.append(float(np.max(np.abs(flat(params) - before))))

    def st(name):
        return flat([opt.state[p][name] for p in params])
    if kind == 0:
        slots = [st("momentum_buffer") if o["momentum"] > 0 else None, st("square_avg"),
                 st("grad_avg") if o["centered"] else None]
    elif kind == 1:
        slots = [None, st("sum"), None]
    elif kind == 2:
        slots = [flat([lion[p] for p in params]), None, None]
    elif kind == 3:
        slots = [st("exp_avg"), st("exp_inf"), None]
    else:
        slots = [st("exp_avg"), st("exp_avg_sq"), None]
    return flat(params), slots, deltas


OPT_NAMES = ["RMSprop", "Adagrad", "Lion", "Adamax", "NAdam"]
OPT_REFS = {0: f"{TORCH} torch.optim.RMSprop(..., foreach=False)", 1: f"{TORCH} torch.optim.Adagrad(..., foreach=False)",
            2: f"lion-pytorch's Lion.step (the docstring's update: p *= 1 - lr wd; p -= lr sign(b1 m + (1 - b1) g);"
               f" m = b2 m + (1 - b2) g), transcribed in {TORCH} float32 operations",
            3: f"{TORCH} torch.optim.Adamax(..., foreach=False)", 4: f"{TORCH} torch.optim.NAdam(..., foreach=False)"}
DEFAULTS = {0: dict(lr=1e-2, alpha=0.99, eps=1e-8, wd=0.0, momentum=0.0, centered=False),
            1: dict(lr=1e-2, lr_decay=0.0, wd=0.0, init_acc=0.0, eps=1e-10),
            2: dict(lr=1e-4, b1=0.9, b2=0.99, wd=0.0),
            3: dict(lr=2e-3, b1=0.9, b2=0.999, eps=1e-8, wd=0.0),
            4: dict(lr=2e-3, b1=0.9, b2=0.999, eps=1e-8, wd=0.0, md=4e-3, decoupled=False)}
ROWS = {0: [("default", [7, 5], 4, {}), ("momentum", [6, 4], 4, dict(momentum=0.9)),
            ("centered", [9], 5, dict(centered=True)), ("centered_momentum_wd", [5, 3], 4,
                                                        dict(centered=True, momentum=0.5, wd=0.01, alpha=0.9)),
            ("one_element", [1], 3, {}), ("large_scale", [6], 2, dict(scale=1e15))],
        1: [("default", [7, 5], 4, {}), ("lr_decay_wd", [6, 4], 5, dict(lr_decay=0.1, wd=0.01)),
            ("initial_accumulator", [9], 3, dict(init_acc=0.5)), ("one_element", [1], 3, {}),
            ("tiny_grads", [6], 3, dict(scale=1e-15))],
        2: [("default", [7, 5], 4, {}), ("weight_decay", [6, 4], 5, dict(lr=1e-3, wd=0.1)),
            ("betas", [9], 4, dict(b1=0.5, b2=0.75)), ("one_element", [1], 3, {})],
        3: [("default", [7, 5], 4, {}), ("weight_decay", [6, 4], 5, dict(wd=0.05)),
            ("betas_eps", [9], 4, dict(b1=0.5, b2=0.75, eps=1e-3)), ("one_element", [1], 3, {}),
            ("large_scale", [6], 2, dict(scale=1e15))],
        4: [("default", [7, 5], 4, {}), ("weight_decay", [6, 4], 5, dict(wd=0.05)),
            ("decoupled", [6, 4], 5, dict(wd=0.05, decoupled=True)), ("momentum_decay", [9], 6, dict(md=0.04)),
            ("one_element", [1], 3, {})]}
SLOT_NAMES = {0: "momentum_buffer, square_avg, grad_avg", 1: "-, sum, -", 2: "exp_avg, -, -",
              3: "exp_avg, exp_inf, -", 4: "exp_avg, exp_avg_sq, -"}


def gen_opt(kind):
    name = OPT_NAMES[kind]
    fix = fx(name, OPT_REFS[kind], f"mojolearn.{name}(params, ...); opt.step(grads) STEPS times; the parameters and"
             f" the state slots ({SLOT_NAMES[kind]})")
    r = rng(name)
    for case, sizes, steps, over in ROWS[kind]:
        o = dict(DEFAULTS[kind])
        o.update(over)
        n = sum(sizes)
        p0 = f32(r.normal(0, 1, n))
        grads = f32(r.normal(0, o.get("scale", 1.0), steps * n))
        pf, slots, deltas = run_torch(kind, sizes, p0, grads, steps, o)
        c = fix.case(case).op("SEQ_OP_OPT").word("KIND", kind).word("STEPS", steps).items(n)
        c.word("CENTERED", int(o.get("centered", False))).word("DECOUPLED", int(o.get("decoupled", False)))
        c.float("LR", o["lr"])
        for key, word in [("alpha", "ALPHA"), ("eps", "EPS"), ("wd", "WD"), ("momentum", "MOMENTUM"),
                          ("lr_decay", "LR_DECAY"), ("init_acc", "INIT_ACC"), ("b1", "BETA1"), ("b2", "BETA2"),
                          ("md", "MOMENTUM_DECAY")]:
            if key in o:
                c.float(word, o[key])
        c.input(sizes, 0).input(p0, 0).input(grads, 0)
        pmag = float(np.max(np.abs(p0))) + 1.0
        c.output(pf, 1, 1e-6, 6e-5 * sum(deltas) + 4e-7 * steps * pmag)
        for s in slots:
            if s is None:
                c.outslot(n, 1)
            else:
                c.output(s, 1, 3e-5, 1e-6 * float(np.max(np.abs(s)) or 1.0))
        c.why("float32 on both sides; 1 - beta and the bias corrections are float32 products here and float64 in"
              " torch, and one fused multiply-add replaces two roundings: the state within rtol 3e-5, each step's"
              " parameter change within 6e-5 of its size")
    return fix


def gen_rmsprop():
    return gen_opt(0)


def gen_adagrad():
    return gen_opt(1)


def gen_lion():
    return gen_opt(2)


def gen_adamax():
    return gen_opt(3)


def gen_nadam():
    return gen_opt(4)


def gen_adafactor():
    fix = fx("Adafactor", f"{TORCH} torch.optim.Adafactor(params, lr, beta2_decay, eps, d, weight_decay, maximize,"
             " foreach=False) in float32", "mojolearn.Adafactor(params, ...); opt.step(grads) STEPS times; the"
             " parameters")
    r = rng("adafactor")
    rows = [("matrix_and_vector", [(6, 4), (5, 0)], 4, {}), ("matrix", [(8, 3)], 5, dict(lr=1e-3)),
            ("vector", [(9, 0)], 4, {}), ("weight_decay", [(4, 4)], 3, dict(wd=0.1)),
            ("maximize", [(3, 5)], 3, dict(maximize=True)), ("eps_given_d", [(5, 5)], 4, dict(eps1=1e-30, d=2.0)),
            ("one_by_one", [(1, 1)], 3, {}), ("tall", [(40, 2)], 3, dict(beta2_decay=-0.5))]
    for case, shapes, steps, over in rows:
        o = dict(lr=1e-2, beta2_decay=-0.8, eps1=None, eps2=1e-3, d=1.0, wd=0.0, maximize=False)
        o.update(over)
        params = [torch.nn.Parameter(torch.tensor(f32(r.normal(0, 1, (rr, cc) if cc else rr)), dtype=torch.float32))
                  for rr, cc in shapes]
        p0 = flat(params)
        n = p0.size
        grads = f32(r.normal(0, 1, steps * n))
        opt = torch.optim.Adafactor(params, lr=o["lr"], beta2_decay=o["beta2_decay"], eps=(o["eps1"], o["eps2"]),
                                    d=o["d"], weight_decay=o["wd"], maximize=o["maximize"], foreach=False)
        deltas = []
        for k in range(steps):
            before = flat(params)
            g, at = grads[k * n:(k + 1) * n], 0
            for p in params:
                p.grad = torch.tensor(g[at:at + p.numel()], dtype=torch.float32).reshape(p.shape)
                at += p.numel()
            opt.step()
            deltas.append(float(np.max(np.abs(flat(params) - before))))
        c = fix.case(case).op("SEQ_OP_ADAFACTOR").word("STEPS", steps).word("MAXIMIZE", int(o["maximize"])).items(n)
        c.float("LR", o["lr"]).float("BETA2_DECAY", o["beta2_decay"]).float("EPS1", -1.0 if o["eps1"] is None
                                                                               else o["eps1"])
        c.float("EPS2", o["eps2"]).float("D", o["d"]).float("WD", o["wd"])
        c.input([v for s in shapes for v in s], 0).input(p0, 0).input(grads, 0)
        c.output(flat(params), 1, 1e-6, 1e-4 * sum(deltas) + 4e-7 * steps * (float(np.max(np.abs(p0))) + 1))
        c.why("float32 on both sides; the relative step, the factored second moment's row and column means and the"
              " RMS clip fold in another order and torch forms beta2_t and rho_t in float64: each step's change"
              " within 1e-4 of its size")
    return fix


def lamb_step(params, state, step, lr, b1, b2, eps, wd, grad_averaging, max_norm, trust_clip, always_adapt,
              bias_correction):
    """timm 1.0 optim/lamb.py Lamb.step for one parameter group, transcribed in torch float32."""
    with torch.no_grad():
        one = torch.tensor(1.0)
        norm_sq = torch.zeros(())
        for p in params:
            norm_sq += p.grad.pow(2).sum()
        global_norm = torch.sqrt(norm_sq)
        clip = one
        if max_norm is not None:
            mx = torch.tensor(max_norm)
            clip = torch.where(global_norm > mx, global_norm / mx, one)
        beta3 = 1 - b1 if grad_averaging else 1.0
        bc1 = 1 - b1 ** step if bias_correction else 1.0
        bc2 = 1 - b2 ** step if bias_correction else 1.0
        for p in params:
            grad = p.grad.div(clip)
            m, v = state.setdefault(p, (torch.zeros_like(p), torch.zeros_like(p)))
            m.mul_(b1).add_(grad, alpha=beta3)
            v.mul_(b2).addcmul_(grad, grad, value=1 - b2)
            denom = (v.sqrt() / (bc2 ** 0.5)).add_(eps)
            update = (m / bc1).div_(denom)
            if wd != 0:
                update.add_(p, alpha=wd)
            if wd != 0 or always_adapt:
                w_norm = p.norm(2.0)
                g_norm = update.norm(2.0)
                ratio = torch.where(w_norm > 0, torch.where(g_norm > 0, w_norm / g_norm, one), one)
                if trust_clip:
                    ratio = torch.minimum(ratio, one)
                update.mul_(ratio)
            p.add_(update, alpha=-lr)


def gen_lamb():
    fix = fx("LAMB", f"timm's Lamb.step (timm/optim/lamb.py: the global gradient-norm clip, Adam moments, the trust"
             f" ratio), transcribed in {TORCH} float32 operations (timm is not in the reference environment)",
             "mojolearn.LAMB(params, ...); opt.step(grads) STEPS times; params, exp_avg, exp_avg_sq")
    r = rng("lamb")
    rows = [("default", [7, 5], 4, {}), ("no_clip", [6, 4], 4, dict(max_norm=None)),
            ("clip_active", [9, 3], 3, dict(max_norm=0.1)), ("no_weight_decay", [6], 4, dict(wd=0.0)),
            ("always_adapt", [6, 2], 4, dict(wd=0.0, always_adapt=True)),
            ("trust_clip", [5, 5], 4, dict(trust_clip=True, wd=0.1)),
            ("no_bias_correction", [8], 3, dict(bias_correction=False)),
            ("no_grad_averaging", [8], 3, dict(grad_averaging=False)), ("one_element", [1], 3, {}),
            ("zero_param_tensor", [4, 3], 2, dict(zero_first=True))]
    for case, sizes, steps, over in rows:
        o = dict(lr=1e-3, b1=0.9, b2=0.999, eps=1e-6, wd=0.01, grad_averaging=True, max_norm=1.0, trust_clip=False,
                 always_adapt=False, bias_correction=True)
        o.update(over)
        n = sum(sizes)
        p0 = f32(r.normal(0, 1, n))
        if o.get("zero_first"):
            p0[:sizes[0]] = 0.0
        grads = f32(r.normal(0, 1, steps * n))
        params = tensors(p0, sizes)
        state = {}
        deltas = []
        for k in range(steps):
            before = flat(params)
            g, at = grads[k * n:(k + 1) * n], 0
            for p, s in zip(params, sizes):
                p.grad = torch.tensor(g[at:at + s], dtype=torch.float32)
                at += s
            lamb_step(params, state, k + 1, o["lr"], o["b1"], o["b2"], o["eps"], o["wd"], o["grad_averaging"],
                      o["max_norm"], o["trust_clip"], o["always_adapt"], o["bias_correction"])
            deltas.append(float(np.max(np.abs(flat(params) - before))))
        c = fix.case(case).op("SEQ_OP_LAMB").word("STEPS", steps).items(n)
        for key, word in [("bias_correction", "BIAS_CORRECTION"), ("grad_averaging", "GRAD_AVERAGING"),
                          ("trust_clip", "TRUST_CLIP"), ("always_adapt", "ALWAYS_ADAPT")]:
            c.word(word, int(o[key]))
        c.float("LR", o["lr"]).float("BETA1", o["b1"]).float("BETA2", o["b2"]).float("EPS", o["eps"])
        c.float("WD", o["wd"]).float("MAX_NORM", -1.0 if o["max_norm"] is None else o["max_norm"])
        c.input(sizes, 0).input(p0, 0).input(grads, 0)
        c.output(flat(params), 1, 1e-6, 1e-4 * sum(deltas) + 4e-7 * steps * (float(np.max(np.abs(p0))) + 1))
        c.output(flat([state[p][0] for p in params]), 1, 2e-5, 1e-7)
        c.output(flat([state[p][1] for p in params]), 1, 4e-5, 1e-9)
        c.why("float32 on both sides; the global and per-tensor norms fold in another order and the bias corrections"
              " are float32 products here: each step's change within 1e-4 of its size, the moments within rtol"
              " 2e-5 / 4e-5")
    return fix


def ln_case(fix, name, x, w, b, eps, dy=None):
    m, d = x.shape
    c = fix.case(name).op("SEQ_OP_LN").word("M", m).word("D", d).word("HAS_W", int(w is not None))
    c.word("HAS_B", int(b is not None)).word("BWD", int(dy is not None)).float("EPS", eps).items(m)
    c.input(x, 0).input(w if w is not None else [0.0], 0).input(b if b is not None else [0.0], 0)
    c.input(dy if dy is not None else [0.0], 0)
    xt = torch.tensor(x, dtype=torch.float64, requires_grad=True)
    wt = None if w is None else torch.tensor(w, dtype=torch.float64, requires_grad=True)
    bt = None if b is None else torch.tensor(b, dtype=torch.float64, requires_grad=True)
    y = F.layer_norm(xt, (d,), wt, bt, eps=float(np.float32(eps)))
    scale = float(np.max(np.abs(w))) if w is not None else 1.0
    if dy is None:
        # the float32 row mean rounds at the magnitude of its partial sums: a fold of depth k errs by at most
        # gamma_k sum |x| (Higham, Accuracy and Stability of Numerical Algorithms, 2nd ed., chapter 4), so the mean by
        # about k u mean|x|, with k the rounding adds on one word's path in the identical fold (sequence/layernorm.mojo
        # _rw_fold_sum: ceil(D / 32) - 1 lane-chain adds after the exact first, ceil(log2 min(D, 32)) tree levels,
        # the division) and u = 2^-24; (x - mean) rstd w carries it times rstd |w|. A row far from 0 next to its
        # deviation ("offset": mean 1e3, deviation 1) makes that, not 2e-6, the float32 bound (torch's own float32
        # Welford mean carries the same order). mean|x|, not |mean|: a row of mixed signs folds partial sums larger
        # than its mean (lane audit-o2; every case's word is the same, their rows being one-signed or under 2e-6).
        xf = np.asarray(x, dtype=np.float64)
        rstd = 1.0 / np.sqrt(xf.var(axis=1) + float(np.float32(eps)))
        k = (-(-d // 32) - 1) + int(np.ceil(np.log2(min(d, 32)))) + (1 if d > 1 else 0)
        mean_term = scale * k * 2.0 ** -24 * float(np.max(np.abs(xf).mean(axis=1) * rstd))
        c.output(y.detach().numpy(), 1, 2e-6, max(2e-6 * scale, mean_term)
                 + (1e-7 * float(np.max(np.abs(b))) if b is not None else 0.0))
        c.why("float32 mean, variance (two folds) and rsqrt against float64: within 2e-6 of |weight| and relative,"
              " or the float32 mean's rounding k 2^-24 mean|x| rstd |weight| where that is larger (a row far from 0)")
        return
    y.backward(torch.tensor(dy, dtype=torch.float64))
    dmag = float(np.max(np.abs(dy))) * scale
    c.output(xt.grad.numpy(), 1, 2e-5, 4e-6 * dmag * (1 + d ** 0.5 / 8))
    if w is not None:
        c.output(wt.grad.numpy(), 1, 2e-5, 4e-6 * m)
    else:
        c.outslot(d, 1)
    if b is not None:
        c.output(bt.grad.numpy(), 1, 1e-6, 2e-7 * m * float(np.max(np.abs(dy))))
    else:
        c.outslot(d, 1)
    c.why("float32 row folds of D products and a cancellation against float64: dx within 2e-5 relative plus 4e-6"
          " |dy| |w|; dweight within 4e-6 of the row count; dbias a column sum within 2e-7 M |dy|")


def gen_layer_norm_forward():
    fix = fx("layer_norm_forward", f"{TORCH} torch.nn.functional.layer_norm(x, (D,), weight, bias, eps) in float64",
             "mojolearn.layer_norm_forward(x, normalized_shape, weight, bias, eps)")
    r = rng("lnf")
    for name, m, d, hw, hb, eps, scale in [("affine", 6, 10, True, True, 1e-5, 1.0), ("plain", 5, 8, False, False,
                                                                                    1e-5, 1.0),
                                           ("weight_only", 4, 7, True, False, 1e-6, 1.0),
                                           ("one_col", 3, 1, True, True, 1e-5, 1.0), ("wide", 2, 513, True, True,
                                                                                    1e-5, 1.0),
                                           ("constant_row", 3, 6, True, True, 1e-5, 0.0),
                                           ("large", 3, 9, True, True, 1e-5, 1e15),
                                           ("offset", 4, 16, False, True, 1e-5, 1.0)]:
        x = f32(r.normal(0, 1, (m, d)) * scale + (1e3 if name == "offset" else 0.0))
        w = f32(r.normal(1, 0.3, d)) if hw else None
        b = f32(r.normal(0, 0.3, d)) if hb else None
        ln_case(fix, name, x, w, b, eps)
    return fix


def gen_layer_norm_backward():
    fix = fx("layer_norm_backward", f"{TORCH} autograd of torch.nn.functional.layer_norm(x, (D,), weight, bias, eps)"
             " in float64", "mojolearn.layer_norm_backward(dy, x, normalized_shape, weight, bias, eps)")
    r = rng("lnb")
    for name, m, d, hw, hb, eps in [("affine", 6, 10, True, True, 1e-5), ("plain", 5, 8, False, False, 1e-5),
                                    ("weight_only", 4, 7, True, False, 1e-6), ("one_row", 1, 12, True, True, 1e-5),
                                    ("wide", 2, 300, True, True, 1e-5), ("eps_large", 4, 5, True, True, 0.5)]:
        x = f32(r.normal(0, 1, (m, d)))
        w = f32(r.normal(1, 0.3, d)) if hw else None
        b = f32(r.normal(0, 0.3, d)) if hb else None
        ln_case(fix, name, x, w, b, eps, dy=f32(r.normal(0, 1, (m, d))))
    return fix


def gen_layernorm():
    fix = fx("LayerNorm", f"{TORCH} torch.nn.LayerNorm(D, eps) as constructed (weight ones, bias zeros) in float64,"
             " forward and autograd backward", "mojolearn.LayerNorm(D, eps); layer(x); layer.backward(dy)"
             " (weight_grad, bias_grad)")
    r = rng("lnc")
    for name, m, d, eps in [("forward", 6, 10, 1e-5), ("forward_wide", 3, 257, 1e-6)]:
        ln_case(fix, name, f32(r.normal(0, 2, (m, d))), np.ones(d), np.zeros(d), eps)
    for name, m, d, eps in [("backward", 5, 9, 1e-5), ("backward_one_row", 1, 16, 1e-5)]:
        ln_case(fix, name, f32(r.normal(0, 2, (m, d))), np.ones(d), np.zeros(d), eps, dy=f32(r.normal(0, 1, (m, d))))
    return fix


BUILDERS = [gen_rmsprop, gen_adagrad, gen_lion, gen_adamax, gen_nadam, gen_adafactor, gen_lamb,
            gen_layer_norm_forward, gen_layer_norm_backward, gen_layernorm]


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
