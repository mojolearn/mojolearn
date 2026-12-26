#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Oracle fixtures of the tensor-op library (`mojolearn.ops.Session.einsum`, `stack`, `slice`, ... ; lane tensor-ops,
2026-12-04; the typed entries autograd/tensor_ops.mojo).

    python3 -I tools/oracle/gen_tensor.py [--write] [--jobs N]

Without --write it reports which files under checks/oracle_fixtures/tensor/ differ from what it would write (exit 1
when any does); with --write it rewrites them. Run with an environment holding torch (CPU) and NumPy (the reference
venv ~/mojolearn-evidence/oracle-venv): torch is called here, offline, ONCE per regeneration; nothing here is
imported by a test or by the product. Each endpoint's fixture is an independent unit, built in a process pool of
`--jobs` workers (default: the host's cores).

The reference: torch (the version on each file's `reference` line) in float64 on the float32-rounded inputs, the
forward and, for every input marked GRAD, the gradient of sum(out * seed) by torch.autograd (seed[i] =
((7 i) mod 11 - 5) / 4, exact in float32). Where PyTorch leaves a result undefined (scatter with repeated
positions), the expectation is Mojolearn's documented rule computed here in NumPy, and the case's `why` says so.

The words (checks/native_tests/oracle_tensor.mojo reads them in order):
  R, D       per input slot, its rank then its dims (the session shape: at least two axes)
  IDS k      input slot k is an integer (ids) tensor (its float32 words are integers)
  GRAD k     input slot k requires a gradient (one gradient output slot per GRAD, in order, after the forward
             outputs)
  A          the call's integer arguments, in order; AX the axes list; SH roll's shifts; EQ einsum's characters
  F          the call's float arguments, in order
  OD         the dims of the first output (its session shape); NOUT the forward output count (default 1)
  OIDS k     forward output k holds int32 words (compared as integers)
"""
import os
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from oracle_fixture import Fixture, main_args, write_family  # noqa: E402

FAMILY = "tensor"
SEED = 20261204
REGEN = "python3 -I tools/oracle/gen_tensor.py --write (the oracle venv: torch CPU, NumPy)"
REF = f"torch {torch.__version__} (CPU, float64 on the float32-rounded inputs), torch.autograd for gradients"
EXACT = (0.0, 0.0)
CLOSE = (2e-5, 2e-6)
WHY_EXACT = "values are moved or compared, never rounded: exact"
WHY_CLOSE = "float32 sums and products in a fixed order against float64: within 2e-5 relative"


def seed_of(n):
    i = np.arange(n)
    return (((7 * i) % 11) - 5) / 4.0


def r32(a):
    return np.asarray(a, dtype=np.float32).astype(np.float64)


def rng(k):
    return np.random.default_rng(SEED + k)


class Spec:
    """One case: inputs (arrays, ids flags, grad flags), words, and the torch function of the float64 tensors."""

    def __init__(self, name, op):
        self.name = name
        self.op = op
        self.ins = []          # (array float64, is_ids, grad)
        self.words = []        # (name, value)
        self.floats = []
        self.fn = None
        self.tol = CLOSE
        self.why = WHY_CLOSE
        self.refuse = None
        self.manual = None     # (outputs list, grads list) when the expectation is Mojolearn's rule
        self.out_ids = ()
        self.rank1 = False     # the endpoint answers torch's (n,) (else a rank below 2 is padded to two axes)

    def inp(self, a, ids=False, grad=False):
        a = np.asarray(a, dtype=np.float64)
        if a.ndim < 2:
            raise ValueError("session inputs have at least two axes")
        self.ins.append((r32(a), ids, grad))
        return self

    def w(self, name, *values):
        for v in values:
            self.words.append((name, int(v)))
        return self

    def f(self, *values):
        self.floats.extend(float(v) for v in values)
        return self


def emit(fix, sp):
    c = fix.case(sp.name).items(1).op(sp.op)
    for k, (a, ids, grad) in enumerate(sp.ins):
        c.word("R", a.ndim)
        for d in a.shape:
            c.word("D", d)
        if ids:
            c.word("IDS", k)
        if grad:
            c.word("GRAD", k)
    for name, v in sp.words:
        c.word(name, v)
    for v in sp.floats:
        c.float("F", v)
    for (a, _, _) in sp.ins:
        c.input(a, 0)
    if sp.refuse is not None:
        c.refuse(sp.refuse)
        return
    if sp.manual is not None:
        outs, grads = sp.manual
    else:
        ts = [torch.tensor(a, dtype=torch.int64 if ids else torch.float64, requires_grad=grad and not ids)
              for (a, ids, grad) in sp.ins]
        res = sp.fn(*ts)
        outs = list(res) if isinstance(res, tuple) else [res]
        grads = []
        if any(g for (_, _, g) in sp.ins):
            o = outs[0]
            loss = (o * torch.tensor(seed_of(o.numel()).reshape(o.shape))).sum()
            gs = torch.autograd.grad(loss, [t for t, (_, ids, g) in zip(ts, sp.ins) if g], allow_unused=True)
            grads = [np.zeros(t.shape) if gg is None else gg.detach().numpy() for t, gg in
                     zip([t for t, (_, _, g) in zip(ts, sp.ins) if g], gs)]
        outs = [o.detach().numpy().astype(np.float64) for o in outs]
    od = list(outs[0].shape)
    while len(od) < 2 and not sp.rank1:
        od.insert(0, 1)
    for d in od:
        c.word("OD", d)
    if len(outs) > 1:
        c.word("NOUT", len(outs))
    for k in sp.out_ids:
        c.word("OIDS", k)
    for k, o in enumerate(outs):
        tol = EXACT if k in sp.out_ids else sp.tol
        c.output(np.asarray(o, dtype=np.float64), 0, tol[0], tol[1])
    for g in grads:
        c.output(np.asarray(g, dtype=np.float64), 0, CLOSE[0], max(CLOSE[1], sp.tol[1]))
    c.why(sp.why + ("; gradients by torch.autograd of sum(out * seed), within 2e-5 relative" if grads else ""))


def fixture(name, specs):
    fix = Fixture(FAMILY, f"mojolearn.ops.Session.{name}", REF, f"Session.{name}", REGEN)
    for sp in specs:
        emit(fix, sp)
    return fix


# ------------------------------------------------------------------ the endpoints

def gen_einsum():
    g = rng(1)
    out = []
    for name, eq, shapes in [("matmul", "ij,jk->ik", [(3, 4), (4, 5)]),
                             ("batched", "bij,bjk->bik", [(2, 3, 4), (2, 4, 2)]),
                             ("implicit-trace-sum", "ii", [(4, 4)]),
                             ("bilinear", "bi,ij,bj->b", [(3, 4), (4, 5), (3, 5)]),
                             ("ellipsis-broadcast", "...ij,jk->...ik", [(2, 1, 3, 4), (4, 2)]),
                             ("outer-to-3d", "ij,k->ijk", [(2, 3), (4,)]),
                             ("diag-extract", "bii->bi", [(2, 3, 3)])]:
        sp = Spec(name, "TNS_EINSUM")
        sp.rank1 = True  # (lane w933a: torch's own shape, one axis or none for a number)
        for k, sh in enumerate(shapes):
            a = g.standard_normal(sh)
            if len(sh) == 1:
                a = a.reshape(sh[0], 1)   # a 1-D array is held as one column
            sp.inp(a, grad=True)
        for ch in eq:
            sp.w("EQ", ord(ch))
        eq_ = eq
        sh_ = shapes
        sp.fn = lambda *t, eq_=eq_, sh_=sh_: torch.einsum(eq_, *[x.reshape(s) for x, s in zip(t, sh_)])
        out.append(sp)
    bad = Spec("refuse-operand-count", "TNS_EINSUM").inp(np.ones((2, 2)))
    for ch in "ij,jk->ik":
        bad.w("EQ", ord(ch))
    bad.refuse = "operand terms"
    out.append(bad)
    return fixture("einsum", out)


def gen_stack():
    g = rng(2)
    out = []
    for axis in (0, 1, 2, -1):
        sp = Spec(f"axis{axis}", "TNS_STACK").w("A", axis)
        for _ in range(3):
            sp.inp(g.standard_normal((2, 3)), grad=True)
        sp.fn = lambda *t, axis=axis: torch.stack(t, dim=axis)
        sp.tol, sp.why = EXACT, WHY_EXACT
        out.append(sp)
    return fixture("stack", out)


def gen_slice():
    g = rng(3)
    out = []
    for name, axis, start, stop, step in [("narrow", 1, 1, 4, 1), ("strided", 1, 0, 7, 2), ("negative", 0, -3, -1, 1),
                                           ("strided-3d", 2, 1, 6, 3), ("clamped", 1, -100, 100, 4)]:
        sh = (4, 7) if axis < 2 else (2, 3, 7)
        sp = Spec(name, "TNS_SLICE").inp(g.standard_normal(sh), grad=True).w("A", axis, start, stop, step)
        def fn(x, axis=axis, start=start, stop=stop, step=step):
            idx = [slice(None)] * x.ndim
            idx[axis] = slice(start, stop, step)
            return x[tuple(idx)]
        sp.fn = fn
        sp.tol, sp.why = EXACT, WHY_EXACT
        out.append(sp)
    e = Spec("refuse-empty", "TNS_SLICE").inp(np.ones((2, 3))).w("A", 1, 2, 2, 1)
    e.refuse = "the slice is empty"
    out.append(e)
    z = Spec("refuse-step", "TNS_SLICE").inp(np.ones((2, 3))).w("A", 1, 0, 3, 0)
    z.refuse = "step must be at least 1"
    out.append(z)
    return fixture("slice", out)


def gen_index_select():
    g = rng(4)
    sp = Spec("repeated", "TNS_INDEX_SELECT").inp(g.standard_normal((4, 3)), grad=True)
    sp.inp(np.array([[2, 0, 2, 3, 2]]), ids=True).w("A", 0)
    sp.fn = lambda x, i: torch.index_select(x, 0, i.reshape(-1))
    sp.tol, sp.why = EXACT, WHY_EXACT + " (a repeated id's gradient is a sum of seeds that are multiples of 1/4)"
    sp2 = Spec("axis1-3d", "TNS_INDEX_SELECT").inp(g.standard_normal((2, 5, 3)), grad=True)
    sp2.inp(np.array([[4, 1]]), ids=True).w("A", 1)
    sp2.fn = lambda x, i: torch.index_select(x, 1, i.reshape(-1))
    sp2.tol, sp2.why = EXACT, WHY_EXACT
    return fixture("index_select", [sp, sp2])


def gen_roll():
    g = rng(5)
    out = []
    for name, shifts, dims in [("one-axis", [2], [1]), ("two-axes", [1, -2], [0, 2]), ("flat", [3], [])]:
        sp = Spec(name, "TNS_ROLL").inp(g.standard_normal((3, 2, 5)), grad=True)
        sp.w("SH", *shifts).w("AX", *dims)
        sp.fn = lambda x, shifts=shifts, dims=dims: (torch.roll(x, shifts, dims) if dims else torch.roll(x, shifts[0]))
        sp.tol, sp.why = EXACT, WHY_EXACT
        out.append(sp)
    return fixture("roll", out)


def gen_tile():
    g = rng(6)
    out = []
    # "fewer-reps": fewer counts than axes, the leading axes take 1 (torch.tile's and numpy.tile's rule; repeat()
    # refuses it, so the reference is torch.tile, equal to x.repeat on the padded counts)
    for name, reps, sh in [("same-rank", [2, 3], (2, 3)), ("added-axis", [2, 1, 2], (3, 2)),
                           ("fewer-reps", [3], (2, 2))]:
        sp = Spec(name, "TNS_TILE").inp(g.standard_normal(sh), grad=True).w("A", *reps)
        sp.fn = lambda x, reps=reps: torch.tile(x, tuple(reps))
        sp.tol, sp.why = EXACT, "copies are exact; each gradient sums at most 6 seeds (multiples of 1/4): exact"
        out.append(sp)
    return fixture("tile", out)


def gen_repeat_interleave():
    g = rng(7)
    sp = Spec("dim1", "TNS_REPEAT_INTERLEAVE").inp(g.standard_normal((2, 3, 2)), grad=True).w("A", 3, 1)
    sp.fn = lambda x: torch.repeat_interleave(x, 3, dim=1)
    sp.tol, sp.why = EXACT, WHY_EXACT
    return fixture("repeat_interleave", [sp])


def gen_tri(upper):
    g = rng(8 if upper else 9)
    out = []
    for k in (0, 1, -1):
        sp = Spec(f"diagonal{k}", "TNS_TRIU" if upper else "TNS_TRIL")
        sp.inp(g.standard_normal((2, 4, 5)), grad=True).w("A", k)
        sp.fn = (lambda x, k=k: torch.triu(x, k)) if upper else (lambda x, k=k: torch.tril(x, k))
        sp.tol, sp.why = EXACT, WHY_EXACT
        out.append(sp)
    return fixture("triu" if upper else "tril", out)


def gen_masked_fill():
    g = rng(10)
    m = (g.standard_normal((1, 5)) > 0).astype(np.float64)
    sp = Spec("broadcast-mask", "TNS_MASKED_FILL").inp(g.standard_normal((3, 5)), grad=True).inp(m).f(-2.5)
    sp.fn = lambda x, mk: x.masked_fill(mk != 0, -2.5)
    sp.tol, sp.why = EXACT, WHY_EXACT
    return fixture("masked_fill", [sp])


def gen_clamp():
    g = rng(11)
    sp = Spec("tensor-bounds", "TNS_CLAMP").inp(g.standard_normal((3, 4)), grad=True)
    sp.inp(-0.5 * np.ones((1, 4)) + 0.1 * g.standard_normal((1, 4)), grad=True)
    sp.inp(0.5 * np.ones((3, 1)), grad=True)
    sp.fn = lambda x, lo, hi: torch.clamp(x, lo, hi)
    sp.tol, sp.why = EXACT, WHY_EXACT
    return fixture("clamp", [sp])


def gen_logical_xor():
    a = np.array([[0.0, 1.0, 2.0, 0.0], [-1.0, 0.0, 0.0, 3.0]])
    b = np.array([[0.0, 0.0, 5.0, 1.0], [1.0, 0.0, 2.0, 0.0]])
    sp = Spec("mixed", "TNS_LOGICAL_XOR").inp(a).inp(b)
    sp.fn = lambda x, y: torch.logical_xor(x, y).double()
    sp.tol, sp.why = EXACT, WHY_EXACT
    return fixture("logical_xor", [sp])


def gen_one_hot():
    ids = np.array([[0, 3, 1], [2, 2, 0]])
    sp = Spec("ids", "TNS_ONE_HOT").inp(ids, ids=True).w("A", 4)
    sp.fn = lambda i: torch.nn.functional.one_hot(i, 4).double()
    sp.tol, sp.why = EXACT, WHY_EXACT
    sp2 = Spec("float-codes", "TNS_ONE_HOT").inp(ids.astype(np.float64)).w("A", 5)
    sp2.fn = lambda c: torch.nn.functional.one_hot(c.long(), 5).double()
    sp2.tol, sp2.why = EXACT, WHY_EXACT
    bad = Spec("refuse-out-of-range", "TNS_ONE_HOT").inp(np.array([[0, 4]]), ids=True).w("A", 4)
    bad.refuse = "gather"
    return fixture("one_hot", [sp, sp2, bad])


def gen_min():
    g = rng(12)
    out = []
    for name, ax, keep in [("all", [], -1), ("axis1", [1], 0), ("axes02-keep", [0, 2], 1)]:
        sp = Spec(name, "TNS_MIN").inp(g.standard_normal((3, 4, 2)), grad=True).w("A", keep).w("AX", *ax)
        def fn(x, ax=ax, keep=keep):
            if not ax:
                return x.amin().reshape(1, 1)
            return x.amin(dim=tuple(ax), keepdim=keep == 1)
        sp.fn = fn
        sp.tol, sp.why = EXACT, WHY_EXACT
        out.append(sp)
    return fixture("min", out)


def gen_argmin():
    x = np.array([[3.0, 1.0, 1.0, 2.0], [0.5, -2.0, 4.0, -2.0], [7.0, 7.0, 7.0, 7.0]])
    sp = Spec("ties-first", "TNS_ARGMIN").inp(x).w("A", 1, 1)
    sp.fn = lambda t: torch.argmin(t, dim=1, keepdim=True).double()
    sp.tol, sp.why = EXACT, WHY_EXACT + " (ties: the first position, as torch)"
    return fixture("argmin", [sp])


def gen_var(take_sqrt):
    g = rng(13 if take_sqrt else 14)
    out = []
    for name, ax, corr, keep in [("all", [], 1, -1), ("axis1", [1], 1, 0), ("axes01-pop-keep", [0, 1], 0, 1)]:
        sp = Spec(name, "TNS_STD" if take_sqrt else "TNS_VAR").inp(3.0 + g.standard_normal((3, 5, 2)), grad=True)
        sp.w("A", corr, keep).w("AX", *ax)
        def fn(x, ax=ax, corr=corr, keep=keep, take_sqrt=take_sqrt):
            f = torch.std if take_sqrt else torch.var
            if not ax:
                return f(x, correction=corr).reshape(1, 1)
            return f(x, dim=tuple(ax), correction=corr, keepdim=keep == 1)
        sp.fn = fn
        out.append(sp)
    return fixture("std" if take_sqrt else "var", out)


def gen_sort(arg):
    g = rng(15)
    out = []
    x = np.round(g.standard_normal((3, 6)) * 2.0) / 2.0 + 0.0   # no -0.0; ties on purpose: stability decides their order
    for desc in (0, 1):
        sp = Spec("descending" if desc else "ascending", "TNS_ARGSORT" if arg else "TNS_SORT")
        sp.inp(x, grad=not arg).w("A", 1, desc)
        if arg:
            sp.fn = lambda t, desc=desc: torch.sort(t, dim=1, descending=bool(desc), stable=True)[1].double()
            sp.out_ids = (0,)
        else:
            sp.fn = lambda t, desc=desc: tuple(r.double() if r.dtype == torch.int64 else r
                                               for r in torch.sort(t, dim=1, descending=bool(desc), stable=True))
            sp.out_ids = (1,)
        sp.tol, sp.why = EXACT, WHY_EXACT + " (stable: equal values keep their order)"
        out.append(sp)
    return fixture("argsort" if arg else "sort", out)


def gen_cumulative(kind):
    g = rng(16 + kind)
    op = ["TNS_CUMPROD", "TNS_CUMMAX", "TNS_CUMMIN"][kind]
    out = []
    for name, axis, rev, sh in [("axis1", 1, 0, (2, 7)), ("axis0-reverse", 0, 1, (5, 3)), ("axis2-3d", 2, 0, (2, 2, 9))]:
        x = 0.5 + 0.8 * g.random(sh) if kind == 0 else g.standard_normal(sh)
        if kind == 0 and name == "axis1":
            x[1, 3] = 0.0        # a zero: the gradient through it is exact
        sp = Spec(name, op).inp(x, grad=True).w("A", axis, rev)
        def fn(t, axis=axis, rev=rev, kind=kind):
            if rev:
                t = torch.flip(t, (axis,))
            r = torch.cumprod(t, axis) if kind == 0 else (torch.cummax(t, axis)[0] if kind == 1 else
                                                          torch.cummin(t, axis)[0])
            return torch.flip(r, (axis,)) if rev else r
        sp.fn = fn
        if kind == 0:
            sp.why = "a product of up to 9 float32 factors in a fixed tree order against float64: within 2e-5"
        else:
            sp.tol, sp.why = EXACT, WHY_EXACT
        out.append(sp)
    return fixture(["cumprod", "cummax", "cummin"][kind], out)


def _scatter_manual(x, axis, idx, src, kind):
    out = x.copy()
    count = np.zeros_like(x)
    for e in np.ndindex(*idx.shape):            # row-major order of index: Mojolearn's documented rule
        t = list(e)
        t[axis] = int(idx[e])
        t = tuple(t)
        v = src[e]
        if kind == "none":
            out[t] = v
        elif kind == "add":
            out[t] += v
        count[t] += 1
    return out, count


def gen_scatter():
    g = rng(20)
    x = g.standard_normal((3, 5))
    idx = np.array([[0, 2, 4], [1, 3, 0]])
    src = g.standard_normal((2, 4))
    out = []
    sp = Spec("dim1-distinct", "TNS_SCATTER").inp(x, grad=True).inp(idx, ids=True).inp(src, grad=True).w("A", 1, 0)
    sp.fn = lambda a, i, b: a.scatter(1, i, b[:, :3])
    sp.tol, sp.why = EXACT, WHY_EXACT
    out.append(sp)
    dup = np.array([[1, 1, 2], [0, 2, 0]])
    s2 = Spec("dim0-repeated-last-wins", "TNS_SCATTER").inp(x).inp(dup, ids=True).inp(src).w("A", 0, 0)
    xs, ss = r32(x), r32(src)
    s2.manual = ([_scatter_manual(xs, 0, dup, ss[:2, :3], "none")[0]], [])
    s2.tol = EXACT
    s2.why = ("PyTorch leaves repeated positions undefined; the expectation is Mojolearn's rule (the last source in "
              "row-major order of index wins), computed in NumPy: exact")
    out.append(s2)
    s3 = Spec("dim0-add", "TNS_SCATTER").inp(x, grad=True).inp(dup, ids=True).inp(src, grad=True).w("A", 0, 1)
    s3.fn = lambda a, i, b: a.scatter_add(0, i, b[:2, :3])
    out.append(s3)
    s4 = Spec("dim0-mean", "TNS_SCATTER").inp(x, grad=True).inp(dup, ids=True).inp(src, grad=True).w("A", 0, 5)
    s4.fn = lambda a, i, b: a.scatter_reduce(0, i, b[:2, :3], "mean", include_self=True)
    out.append(s4)
    for name, kind, red in [("dim1-prod", 2, "prod"), ("dim1-amax", 3, "amax"), ("dim1-amin", 4, "amin")]:
        s5 = Spec(name, "TNS_SCATTER").inp(x).inp(np.array([[0, 0, 4], [1, 3, 1]]), ids=True).inp(src)
        s5.w("A", 1, kind)
        s5.fn = lambda a, i, b, red=red: a.scatter_reduce(1, i, b[:, :3], red, include_self=True)
        if kind != 2:
            s5.tol, s5.why = EXACT, WHY_EXACT
        out.append(s5)
    bad = Spec("refuse-prod-gradient", "TNS_SCATTER").inp(x, grad=True).inp(idx, ids=True).inp(src).w("A", 1, 2)
    bad.refuse = "no gradient is defined through ScatterND"
    out.append(bad)
    return fixture("scatter", out)


def gen_small():
    g = rng(30)
    fixes = []
    for name, op, fn, sh, tol in [("neg", "TNS_NEG", lambda x: -x, (3, 4), EXACT),
                                  ("square", "TNS_SQUARE", lambda x: x * x, (3, 4), CLOSE),
                                  ("rsqrt", "TNS_RSQRT", torch.rsqrt, (3, 4), CLOSE)]:
        x = g.standard_normal(sh)
        if name == "rsqrt":
            x = 0.1 + np.abs(x)
        sp = Spec("basic", op).inp(x, grad=True)
        sp.fn = fn
        sp.tol, sp.why = tol, (WHY_EXACT if tol == EXACT else "two correctly rounded float32 steps: within 2e-5")
        fixes.append(fixture(name, [sp]))
    sp = Spec("basic", "TNS_OUTER").inp(g.standard_normal((4, 1)), grad=True).inp(g.standard_normal((1, 3)), grad=True)
    sp.fn = lambda a, b: torch.outer(a.reshape(-1), b.reshape(-1))
    sp.why = "one rounded product per cell: within 2e-5"
    fixes.append(fixture("outer", [sp]))
    out = []
    for name, start, stop, step in [("count", 0.0, 6.0, 1.0), ("fractional", -1.0, 1.0, 0.25), ("down", 3.0, -2.0, -1.5)]:
        sp = Spec(name, "TNS_ARANGE").f(start, stop, step)
        sp.fn = lambda start=start, stop=stop, step=step: torch.arange(start, stop, step, dtype=torch.float64)
        sp.rank1 = True  # (lane w642, N5: Session.arange is torch's 1-D tensor)
        sp.why = "one product and one sum rounded to float32: within 2e-5"
        out.append(sp)
    fixes.append(fixture("arange", out))
    out = []
    for n, m in [(3, 3), (2, 4)]:
        sp = Spec(f"{n}x{m}", "TNS_EYE").w("A", n, m)
        sp.fn = lambda n=n, m=m: torch.eye(n, m, dtype=torch.float64)
        sp.tol, sp.why = EXACT, WHY_EXACT
        out.append(sp)
    fixes.append(fixture("eye", out))
    return fixes


BUILDERS = [gen_einsum, gen_stack, gen_slice, gen_index_select, gen_roll, gen_tile, gen_repeat_interleave,
            lambda: gen_tri(False), lambda: gen_tri(True), gen_masked_fill, gen_clamp, gen_logical_xor, gen_one_hot,
            gen_min, gen_argmin, lambda: gen_var(False), lambda: gen_var(True), lambda: gen_sort(False),
            lambda: gen_sort(True), lambda: gen_cumulative(0), lambda: gen_cumulative(1), lambda: gen_cumulative(2),
            gen_scatter, gen_small]


def build(k):
    torch.set_num_threads(1)
    r = BUILDERS[k]()
    return r if isinstance(r, list) else [r]


def main():
    argv = sys.argv[1:]
    jobs = os.cpu_count() or 1
    if "--jobs" in argv:
        k = argv.index("--jobs")
        jobs = int(argv[k + 1])
        del argv[k:k + 2]
    write = main_args(argv)
    # each builder is an independent unit: one process per unit across `jobs` workers
    with ProcessPoolExecutor(max_workers=max(1, jobs)) as pool:
        fixtures = [f for fs in pool.map(build, range(len(BUILDERS))) for f in fs]
    differ = write_family(FAMILY, fixtures, write)
    sys.exit(1 if differ and not write else 0)


if __name__ == "__main__":
    main()
