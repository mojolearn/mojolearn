#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Oracle fixtures of the convolution, pooling and batch-norm layers (`mojolearn.Conv2d`, `Conv1d`, `MaxPool2d`,
`AvgPool2d`, `MaxPool1d`, `AvgPool1d`, `AdaptiveAvgPool2d`, `AdaptiveMaxPool2d`, `BatchNorm2d`, `BatchNorm1d`; lane
oracle-G6, 2026-12-04).

    ~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_cnn.py [--write] [--jobs N]

Without --write it reports which files under checks/oracle_fixtures/cnn/ differ from what it would write (exit 1
when any does); with --write it rewrites them. torch (CPU, float64 on the float32-rounded inputs) is called here,
offline, ONCE per regeneration; nothing here is imported by a test or by the product.

The fixture's words are the layer's admitted settings (the words the door's UNPACK forms, x_cnn/conv_run.mojo and
x_cnn/pool_run.mojo): `op` CONV, MAX or AVG; N C H W the input (a 1-d layer is its 2-d form over (N, C, 1, L), as
the door runs it); CONV: OC KH KW SH SW DH DW GROUPS, the pads PT PB PL PR (or SAME 1: the door's
`conv_run_same_pads`), MODE (0 zeros, 1 reflect, 2 replicate, 3 circular) and BIAS; pools: KH KW SH SW PH PW DH DW,
INCLUDE_PAD, CEIL and DIVISOR (0: none). Input slots: CONV x, weight, bias (OC words, zeros without a bias), the
output gradient; pools x and the output gradient. Output slots: the forward, then the input gradient, then (CONV)
the weight and bias gradients. The check is checks/native_tests/oracle_cnn.mojo.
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

FAMILY = "cnn"
SEED = 20261204
REGEN = "~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_cnn.py --write"
TORCH = f"torch {torch.__version__.split('+')[0]}"
MODES = {"zeros": 0, "reflect": 1, "replicate": 2, "circular": 3}


def fx(name, function, call):
    return Fixture(FAMILY, "mojolearn." + name, f"{TORCH} {function} (float64 forward and autograd backward)", call,
                   REGEN)


def rng(tag):
    return np.random.default_rng([SEED, sum(map(ord, tag))])


def t64(a):
    return torch.tensor(np.asarray(a, dtype=np.float64), dtype=torch.float64, requires_grad=True)


CONV_WHY = ("float32 sums of C/groups*KH*KW products against float64: 1e-5 relative plus 2e-5 absolute covers the "
            "rounding of a sum of at most a few hundred unit-scale products")


def conv_case(f, r, name, n, c, hw, oc, k, s=(1, 1), p=(0, 0), d=(1, 1), groups=1, mode="zeros", bias=True,
              same=False):
    h, w = hw
    x = f32(r.normal(size=(n, c, h, w)))
    wt = f32(r.normal(size=(oc, c // groups, k[0], k[1])) / np.sqrt(c // groups * k[0] * k[1]))
    b = f32(r.normal(size=oc) * 0.5) if bias else np.zeros(oc)
    if same:
        th, tw = d[0] * (k[0] - 1), d[1] * (k[1] - 1)
        pads = (th // 2, th - th // 2, tw // 2, tw - tw // 2)
    else:
        pads = (p[0], p[0], p[1], p[1])
    xt, wtt, bt = t64(x), t64(wt), t64(b)
    # the padding torch's layer applies: F.pad (left, right, top, bottom) in the layer's mode, then a valid conv
    xp = F.pad(xt, (pads[2], pads[3], pads[0], pads[1]), mode="constant" if mode == "zeros" else mode)
    y = F.conv2d(xp, wtt, bt if bias else None, stride=s, dilation=d, groups=groups)
    g = f32(r.normal(size=tuple(y.shape)))
    y.backward(torch.tensor(g))
    cs = f.case(name)
    cs.items(n).op("CONV")
    for key, v in (("N", n), ("C", c), ("H", h), ("W", w), ("OC", oc), ("KH", k[0]), ("KW", k[1]), ("SH", s[0]),
                   ("SW", s[1]), ("DH", d[0]), ("DW", d[1]), ("GROUPS", groups), ("MODE", MODES[mode]),
                   ("BIAS", 1 if bias else 0), ("SAME", 1 if same else 0), ("PT", pads[0]), ("PB", pads[1]),
                   ("PL", pads[2]), ("PR", pads[3])):
        cs.word(key, v)
    cs.input(x, 0).input(wt, 0).input(b, 0).input(g, 0)
    cs.output(y.detach().numpy(), 0, 1e-5, 2e-5)
    cs.output(xt.grad.numpy(), 0, 1e-5, 2e-5)
    cs.output(wtt.grad.numpy(), 0, 1e-5, 2e-5 * max(1, n * y.shape[2] * y.shape[3]) ** 0.5)
    if bias:
        cs.output(bt.grad.numpy(), 0, 1e-5, 2e-5 * max(1, n * y.shape[2] * y.shape[3]) ** 0.5)
    cs.why(CONV_WHY + ("; dW and db sum N*OH*OW terms: their absolute band grows with its square root"))
    return cs


def gen_conv2d():
    f = fx("Conv2d", "torch.nn.functional.conv2d after torch.nn.functional.pad in the padding mode (Conv2d's own "
           "_conv_forward)", "mojolearn.Conv2d(...).forward(X) and its backward")
    r = rng("conv2d")
    conv_case(f, r, "plain", 2, 3, (7, 6), 4, (3, 3))
    conv_case(f, r, "stride_pad", 2, 3, (9, 8), 5, (3, 2), s=(2, 2), p=(1, 1))
    conv_case(f, r, "dilation", 1, 2, (9, 9), 3, (3, 3), d=(2, 2), p=(2, 1))
    conv_case(f, r, "no_bias", 2, 3, (6, 6), 4, (2, 2), bias=False)
    conv_case(f, r, "groups", 2, 4, (6, 7), 6, (3, 3), p=(1, 1), groups=2)
    conv_case(f, r, "depthwise", 1, 3, (5, 5), 3, (3, 3), p=(1, 1), groups=3)
    conv_case(f, r, "reflect", 2, 2, (6, 6), 3, (3, 3), p=(1, 2), mode="reflect")
    conv_case(f, r, "replicate", 2, 2, (5, 7), 3, (3, 3), p=(2, 1), mode="replicate")
    conv_case(f, r, "circular", 1, 2, (6, 5), 2, (3, 3), p=(1, 1), mode="circular")
    conv_case(f, r, "same_even_kernel", 1, 2, (6, 6), 3, (4, 2), same=True)
    conv_case(f, r, "same_dilated", 1, 2, (7, 7), 2, (3, 3), d=(2, 1), same=True)
    conv_case(f, r, "one_pixel", 1, 3, (1, 1), 2, (1, 1))
    return f


def gen_conv1d():
    f = fx("Conv1d", "torch.nn.functional.conv1d semantics, computed as conv2d over (N, C, 1, L) after "
           "torch.nn.functional.pad", "mojolearn.Conv1d(...).forward(X) and its backward")
    r = rng("conv1d")
    conv_case(f, r, "plain", 2, 3, (1, 12), 4, (1, 3))
    conv_case(f, r, "stride_pad", 2, 2, (1, 15), 3, (1, 4), s=(1, 3), p=(0, 2))
    conv_case(f, r, "dilation_groups", 1, 4, (1, 16), 4, (1, 3), d=(1, 3), groups=2)
    conv_case(f, r, "reflect", 1, 2, (1, 9), 2, (1, 3), p=(0, 2), mode="reflect")
    conv_case(f, r, "same", 2, 2, (1, 10), 3, (1, 4), same=True)
    return f


POOL_WHY = {
    "MAX": ("the forward is one of the input words (exact); the input gradient routes each output gradient to the "
            "first maximum of its window (torch's CPU tie rule), a sum of at most a few float32 words"),
    "AVG": ("float32 window means against float64: 1e-5 relative plus 1e-6 absolute"),
}


def pool_case(f, r, name, op, shape, k, s, p=(0, 0), d=(1, 1), include_pad=True, ceil=False, divisor=0, ties=False,
              nan_at=None):
    x = r.integers(0, 3, size=shape).astype(np.float64) if ties else r.normal(size=shape)
    if nan_at is not None:
        x[nan_at] = np.nan
    x = f32(x)
    xt = t64(x)
    if op == "MAX":
        y = F.max_pool2d(xt, k, s, p, d, ceil_mode=ceil)
    else:
        y = F.avg_pool2d(xt, k, s, p, ceil_mode=ceil, count_include_pad=include_pad,
                         divisor_override=divisor or None)
    g = f32(r.normal(size=tuple(y.shape)))
    y.backward(torch.tensor(g))
    cs = f.case(name)
    cs.items(shape[0]).op(op)
    for key, v in (("N", shape[0]), ("C", shape[1]), ("H", shape[2]), ("W", shape[3]), ("KH", k[0]), ("KW", k[1]),
                   ("SH", s[0]), ("SW", s[1]), ("PH", p[0]), ("PW", p[1]), ("DH", d[0]), ("DW", d[1]),
                   ("INCLUDE_PAD", 1 if include_pad else 0), ("CEIL", 1 if ceil else 0), ("DIVISOR", divisor)):
        cs.word(key, v)
    cs.input(x, 0).input(g, 0)
    if op == "MAX":
        cs.output(y.detach().numpy(), 0, 0.0, 0.0)
        cs.output(np.nan_to_num(xt.grad.numpy()), 0, 1e-6, 1e-6)
    else:
        cs.output(y.detach().numpy(), 0, 1e-5, 1e-6)
        cs.output(xt.grad.numpy(), 0, 1e-5, 1e-6)
    cs.why(POOL_WHY[op])
    return cs


def gen_maxpool2d():
    f = fx("MaxPool2d", "torch.nn.functional.max_pool2d", "mojolearn.MaxPool2d(...).forward(X) and its backward")
    r = rng("maxpool2d")
    sh = (2, 3, 7, 8)
    pool_case(f, r, "k2s2", "MAX", sh, (2, 2), (2, 2))
    pool_case(f, r, "k3s2p1", "MAX", sh, (3, 3), (2, 2), (1, 1))
    pool_case(f, r, "overlap_ties", "MAX", sh, (3, 3), (1, 1), (1, 1), ties=True)
    pool_case(f, r, "dilation", "MAX", sh, (2, 2), (1, 2), (1, 1), (2, 2))
    pool_case(f, r, "ceil", "MAX", sh, (3, 3), (2, 2), (1, 0), ceil=True)
    pool_case(f, r, "rect", "MAX", sh, (2, 3), (2, 1), (0, 1))
    pool_case(f, r, "nan_wins", "MAX", (1, 1, 4, 4), (2, 2), (2, 2), nan_at=(0, 0, 1, 2))
    return f


def gen_avgpool2d():
    f = fx("AvgPool2d", "torch.nn.functional.avg_pool2d", "mojolearn.AvgPool2d(...).forward(X) and its backward")
    r = rng("avgpool2d")
    sh = (2, 3, 7, 8)
    pool_case(f, r, "k2s2", "AVG", sh, (2, 2), (2, 2))
    pool_case(f, r, "k3s1p1_include", "AVG", sh, (3, 3), (1, 1), (1, 1), include_pad=True)
    pool_case(f, r, "k3s1p1_exclude", "AVG", sh, (3, 3), (1, 1), (1, 1), include_pad=False)
    pool_case(f, r, "ceil_include", "AVG", sh, (3, 3), (2, 2), (1, 1), include_pad=True, ceil=True)
    pool_case(f, r, "ceil_exclude", "AVG", sh, (2, 3), (2, 2), (0, 1), include_pad=False, ceil=True)
    pool_case(f, r, "divisor", "AVG", sh, (3, 2), (2, 3), (1, 0), divisor=5)
    pool_case(f, r, "ceil_divisor", "AVG", sh, (2, 2), (3, 3), (1, 1), ceil=True, divisor=3)
    return f


def gen_maxpool1d():
    f = fx("MaxPool1d", "torch.nn.functional.max_pool1d semantics, as max_pool2d over (N, C, 1, L)",
           "mojolearn.MaxPool1d(...).forward(X) and its backward")
    r = rng("maxpool1d")
    pool_case(f, r, "k3s2p1", "MAX", (2, 3, 1, 11), (1, 3), (1, 2), (0, 1))
    pool_case(f, r, "k2s2", "MAX", (2, 2, 1, 10), (1, 2), (1, 2))
    pool_case(f, r, "dilation_ceil", "MAX", (1, 2, 1, 13), (1, 3), (1, 2), (0, 1), (1, 2), ceil=True)
    return f


def gen_avgpool1d():
    f = fx("AvgPool1d", "torch.nn.functional.avg_pool1d semantics, as avg_pool2d over (N, C, 1, L)",
           "mojolearn.AvgPool1d(...).forward(X) and its backward")
    r = rng("avgpool1d")
    pool_case(f, r, "k4s2p2_exclude", "AVG", (2, 3, 1, 11), (1, 4), (1, 2), (0, 2), include_pad=False)
    pool_case(f, r, "k3s3", "AVG", (2, 2, 1, 12), (1, 3), (1, 3))
    pool_case(f, r, "ceil_include", "AVG", (1, 2, 1, 10), (1, 3), (1, 2), (0, 1), include_pad=True, ceil=True)
    return f


def adaptive_case(f, r, name, op, shape, osz, ties=False):
    x = r.integers(0, 3, size=shape).astype(np.float64) if ties else r.normal(size=shape)
    x = f32(x)
    xt = t64(x)
    y = (F.adaptive_max_pool2d if op == "ADAPTIVE_MAX" else F.adaptive_avg_pool2d)(xt, osz)
    g = f32(r.normal(size=tuple(y.shape)))
    y.backward(torch.tensor(g))
    cs = f.case(name)
    cs.items(shape[0]).op(op)
    for key, v in (("N", shape[0]), ("C", shape[1]), ("H", shape[2]), ("W", shape[3]), ("OH", osz[0]),
                   ("OW", osz[1])):
        cs.word(key, v)
    cs.input(x, 0).input(g, 0)
    if op == "ADAPTIVE_MAX":
        cs.output(y.detach().numpy(), 0, 0.0, 0.0)
        cs.output(xt.grad.numpy(), 0, 1e-6, 1e-6)
        cs.why(POOL_WHY["MAX"] + "; the windows are torch's floor(i H / OH) .. ceil((i + 1) H / OH)")
    else:
        cs.output(y.detach().numpy(), 0, 1e-5, 1e-6)
        cs.output(xt.grad.numpy(), 0, 1e-5, 1e-6)
        cs.why(POOL_WHY["AVG"] + "; the windows are torch's floor(i H / OH) .. ceil((i + 1) H / OH)")
    return cs


def gen_adaptive_avg():
    f = fx("AdaptiveAvgPool2d", "torch.nn.functional.adaptive_avg_pool2d",
           "mojolearn.AdaptiveAvgPool2d(output_size).forward(X) and its backward")
    r = rng("adaptive_avg")
    adaptive_case(f, r, "global", "ADAPTIVE_AVG", (3, 4, 6, 8), (1, 1))
    adaptive_case(f, r, "dividing", "ADAPTIVE_AVG", (2, 3, 6, 8), (3, 2))
    adaptive_case(f, r, "non_dividing", "ADAPTIVE_AVG", (2, 3, 7, 5), (3, 2))
    adaptive_case(f, r, "overlapping", "ADAPTIVE_AVG", (2, 2, 7, 5), (4, 4))
    adaptive_case(f, r, "upsizing", "ADAPTIVE_AVG", (1, 2, 3, 4), (5, 6))
    return f


def gen_adaptive_max():
    f = fx("AdaptiveMaxPool2d", "torch.nn.functional.adaptive_max_pool2d",
           "mojolearn.AdaptiveMaxPool2d(output_size).forward(X) and its backward")
    r = rng("adaptive_max")
    adaptive_case(f, r, "global", "ADAPTIVE_MAX", (3, 4, 6, 8), (1, 1))
    adaptive_case(f, r, "dividing", "ADAPTIVE_MAX", (2, 3, 6, 8), (2, 4))
    adaptive_case(f, r, "non_dividing", "ADAPTIVE_MAX", (2, 3, 7, 5), (2, 5))
    adaptive_case(f, r, "overlapping_ties", "ADAPTIVE_MAX", (2, 2, 7, 5), (4, 4), ties=True)
    return f


BN_WHY = ("float32 channel mean, variance and normalization against float64 torch.nn.functional.batch_norm: 1e-4 "
          "relative plus 1e-5 absolute; the running statistics use the unbiased variance (torch)")


def bn_case(f, r, name, shape, training, momentum=0.1, gamma_beta=True):
    n, c = shape[0], shape[1]
    hw = int(np.prod(shape[2:])) if len(shape) > 2 else 1
    x = f32(r.normal(size=shape) * 2.0 + 0.5)
    gamma = f32(r.uniform(0.5, 1.5, size=c)) if gamma_beta else np.ones(c)
    beta = f32(r.normal(size=c)) if gamma_beta else np.zeros(c)
    rm = f32(r.normal(size=c) * 0.2) if not training else np.zeros(c)
    rv = f32(r.uniform(0.5, 2.0, size=c)) if not training else np.ones(c)
    xt, gt, bt = t64(x), t64(gamma), t64(beta)
    rmt = torch.tensor(rm, dtype=torch.float64)
    rvt = torch.tensor(rv, dtype=torch.float64)
    # momentum None: torch's cumulative average, whose first factor is 1 / 1
    y = F.batch_norm(xt, rmt, rvt, gt, bt, training=training, momentum=1.0 if momentum is None else momentum,
                     eps=1e-5)
    g = f32(r.normal(size=shape))
    y.backward(torch.tensor(g))
    cs = f.case(name)
    cs.items(n).op("BN")
    for key, v in (("N", n), ("C", c), ("HW", hw), ("TRAINING", 1 if training else 0),
                   ("HAS_MOMENTUM", 0 if momentum is None else 1)):
        cs.word(key, v)
    cs.float("MOMENTUM", 0.1 if momentum is None else momentum)
    cs.input(x, 0).input(gamma, 0).input(beta, 0).input(rm, 0).input(rv, 0).input(g, 0)
    cs.output(y.detach().numpy(), 0, 1e-4, 1e-5)
    cs.output(xt.grad.numpy(), 0, 1e-4, 1e-5)
    cs.output(gt.grad.numpy(), 0, 1e-4, 1e-4)
    cs.output(bt.grad.numpy(), 0, 1e-4, 1e-4)
    cs.output(rmt.numpy(), 0, 1e-5, 1e-6)
    cs.output(rvt.numpy(), 0, 1e-5, 1e-6)
    cs.why(BN_WHY)
    return cs


def gen_bn2d():
    f = fx("BatchNorm2d", "torch.nn.functional.batch_norm over (N, C, H, W)",
           "mojolearn.BatchNorm2d(C).forward(X) (training or eval) and its backward")
    r = rng("bn2d")
    bn_case(f, r, "training", (4, 3, 5, 6), True)
    bn_case(f, r, "training_momentum_0_3", (2, 2, 4, 4), True, momentum=0.3)
    bn_case(f, r, "cumulative_first_batch", (3, 2, 3, 3), True, momentum=None)
    bn_case(f, r, "eval_running_stats", (2, 3, 4, 5), False)
    bn_case(f, r, "two_rows_one_pixel", (2, 4, 1, 1), True)
    return f


def gen_bn1d():
    f = fx("BatchNorm1d", "torch.nn.functional.batch_norm over (N, C) and (N, C, L)",
           "mojolearn.BatchNorm1d(C).forward(X) (training or eval) and its backward")
    r = rng("bn1d")
    bn_case(f, r, "features", (16, 5), True)
    bn_case(f, r, "sequence", (3, 4, 7), True)
    bn_case(f, r, "eval", (6, 3), False)
    return f


BUILDERS = [gen_conv2d, gen_conv1d, gen_maxpool2d, gen_avgpool2d, gen_maxpool1d, gen_avgpool1d, gen_adaptive_avg,
            gen_adaptive_max, gen_bn2d, gen_bn1d]


def build(unit):
    torch.set_num_threads(1)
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
