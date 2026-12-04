#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Oracle fixtures of the neural blocks (lane oracle-G2c, 2026-12-04): `TransformerBlock`, `Mamba1Block` and
`Mamba2Block`, forward (stateless and carried state) and backward, and `Sequential` (predict and full-batch fits).

    python3 -I tools/oracle/gen_blocks.py [--write] [--jobs N]

Without --write it reports which files under checks/oracle_fixtures/blocks/ differ from what it would write (exit 1
when any does); with --write it rewrites them. Run it with an environment holding torch 2.15 (CPU): torch is called
here, offline, ONCE per regeneration; nothing here is imported by a test or by the product.

References. Neither Hugging Face transformers nor mamba_ssm is in the reference environment, so the blocks are their
modules' documented equations transcribed below in torch float64 with autograd for the backward:
- TransformerBlock: transformers `LlamaDecoderLayer.forward` (LlamaRMSNorm eps 1e-6, rotate_half RoPE with
  inv_freq = theta^(-2i/head_dim), theta 10000, eager causal attention with repeat_kv grouped-query heads and
  scale head_dim^-1/2, the SiLU-gated MLP, two residuals); the sliding window attends positions [p - W + 1, p].
- Mamba1Block: transformers `MambaBlock.forward` with `MambaMixer.slow_forward` (MambaRMSNorm eps 1e-5, in_proj
  split x | z, causal depthwise conv1d kernel 4 with bias over the carried window, SiLU, x_proj split dt | B | C,
  softplus(dt_proj(dt)), A = -exp(A_log), h = exp(dt A) h + dt B x, y = C.h + D x, y silu(z), out_proj, residual).
  The carried state is HF's cache: conv_state = the last 4 pre-conv inputs (oldest first), ssm_state (B, d_inner, 16).
- Mamba2Block: transformers `Mamba2Mixer.torch_forward` at n_groups 1, d_mlp 0 (in_proj split z | xBC | dt, conv over
  xBC, SiLU, split x | B | C, dt = clamp(softplus(dt + dt_bias), lo, hi), per-head scalar A = -exp(A_log),
  h = exp(dt A) h + dt x B^T, y = C.h + D x, MambaRMSNormGated (gate first, eps 1e-5), out_proj, the block's
  RMSNorm and residual). The recurrence is written token by token: the chunked SSD is the same sum.

The fixture's words are this family's (checks/native_tests/oracle_blocks.mojo maps them onto the host bodies):
- op TF_FWD: B, L, DM, NH, NKV, HD, IT, WINDOW, L1 (0: one stateless call; > 0: two carried calls, L1 then L - L1
  tokens on one cache of capacity L). Inputs: x (B, L, DM), then the nine weights in torch [out, in] layout
  (input_layernorm, post_attention_layernorm, q, k, v, o, gate, up, down). Output y (B, L, DM) (the carried form
  writes the two calls' rows in token order).
- op TF_BWD: B, L, DM, NH, NKV, HD, IT, WINDOW. Inputs x, the nine weights, dy. Outputs dx and the nine weight
  gradients.
- op M1_FWD: B, L, DM. Inputs x, the ten weights (norm, in_proj, conv1d (d_inner, 4), conv1d bias, x_proj, dt_proj,
  dt_proj bias, A_log, D, out_proj), the initial conv window (B, d_inner, 4) and ssm state (B, d_inner, 16). Outputs
  y, the final conv window, the final ssm state.
- op M1_BWD: B, L, DM. Inputs x, the ten weights, dy. Outputs dx and the ten weight gradients (zero state).
- op M2_FWD: B, L, DM, L1 (0: one call; > 0: two carried calls); floats DT_LO, DT_HI. Inputs x, the nine weights
  (block norm, in_proj, conv1d (CD, 4), conv1d bias, dt_bias, A_log, D, gated norm, out_proj). Outputs y and the
  final ssm state (B, H, 64, 128) when the case compares it.
- op M2_BWD: B, L, DM; floats DT_LO, DT_HI. Inputs x, the nine weights, dy. Outputs dx and the nine weight gradients.
- op SEQ_PRED: ROWS, F, ARCH (0: linear(H) relu linear(O); 1: linear(H) tanh linear(O) sigmoid), H, O. Inputs x and
  the flat parameters in Mojolearn's order (per Linear its weight (in, out) row-major, then its bias). Output the raw
  predictions.
- op SEQ_FIT: as SEQ_PRED plus OPT (0 sgd, 1 adam), EPOCHS, float LR. Inputs x, the planted parameters, y. Outputs
  the parameters after EPOCHS full-batch steps and the per-epoch losses (torch.optim.SGD / Adam, MSELoss).
`Sequential`'s reference is torch.nn.Sequential itself (`seq_model`), not a transcription.
"""
import math
import os
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from oracle_fixture import Fixture, f32, main_args, write_family  # noqa: E402

FAMILY = "blocks"
SEED = 20261204
REGEN = "python3 -I tools/oracle/gen_blocks.py --write"
TORCH = f"torch {torch.__version__.split('+')[0]}"
D = torch.float64

torch.set_num_threads(1)


def fx(name, reference, call):
    return Fixture(FAMILY, "mojolearn." + name, reference, call, REGEN)


def rng(tag):
    return np.random.default_rng([SEED, sum(map(ord, tag))])


def t64(a, grad=False):
    return torch.tensor(np.asarray(a, dtype=np.float64), dtype=D, requires_grad=grad)


def amax(a):
    return float(np.max(np.abs(np.asarray(a, dtype=np.float64)))) if np.size(a) else 0.0


# ---------------------------------------------------------------------------------------------------------------
# TransformerBlock: transformers LlamaDecoderLayer
# ---------------------------------------------------------------------------------------------------------------

def rms(x, w, eps):
    return w * (x * torch.rsqrt((x * x).mean(-1, keepdim=True) + eps))


def rotate_half(x):
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def llama_block(x, w, nh, nkv, hd, window, pos0=0, past_k=None, past_v=None):
    """x (B, L, DM); w the nine weights; past_k / past_v (B, nkv, P, hd) roped keys and values of positions
    0 .. pos0 - 1. Returns y and the full roped keys / values."""
    n1, n2, wq, wk, wv, wo, wg, wu, wd = w
    b, l, dm = x.shape
    h = rms(x, n1, 1e-6)
    q = (h @ wq.T).view(b, l, nh, hd).transpose(1, 2)
    k = (h @ wk.T).view(b, l, nkv, hd).transpose(1, 2)
    v = (h @ wv.T).view(b, l, nkv, hd).transpose(1, 2)
    inv = 1.0 / (10000.0 ** (torch.arange(0, hd, 2, dtype=D) / hd))
    pos = torch.arange(pos0, pos0 + l, dtype=D)
    fr = torch.outer(pos, inv)
    emb = torch.cat((fr, fr), dim=-1)
    cos, sin = emb.cos(), emb.sin()
    q = q * cos + rotate_half(q) * sin
    k = k * cos + rotate_half(k) * sin
    if past_k is not None:
        k = torch.cat((past_k, k), dim=2)
        v = torch.cat((past_v, v), dim=2)
    rep = nh // nkv
    kk = k.repeat_interleave(rep, dim=1)
    vv = v.repeat_interleave(rep, dim=1)
    s = (q @ kk.transpose(-1, -2)) / math.sqrt(hd)
    qpos = torch.arange(pos0, pos0 + l).view(l, 1)
    kpos = torch.arange(0, pos0 + l).view(1, pos0 + l)
    allowed = kpos <= qpos
    if window > 0:
        allowed = allowed & (kpos > qpos - window)
    s = s.masked_fill(~allowed, float("-inf"))
    p = torch.softmax(s, dim=-1)
    a = (p @ vv).transpose(1, 2).reshape(b, l, nh * hd)
    x1 = x + a @ wo.T
    h2 = rms(x1, n2, 1e-6)
    y = x1 + (F.silu(h2 @ wg.T) * (h2 @ wu.T)) @ wd.T
    return y, k, v


def tf_weights(r, dm, nh, nkv, hd, it):
    qw, kw = nh * hd, nkv * hd
    s = 1.0 / math.sqrt(dm)
    return [f32(r.normal(1.0, 0.2, dm)), f32(r.normal(1.0, 0.2, dm)), f32(r.normal(0, s, (qw, dm))),
            f32(r.normal(0, s, (kw, dm))), f32(r.normal(0, s, (kw, dm))), f32(r.normal(0, 1 / math.sqrt(qw), (dm, qw))),
            f32(r.normal(0, s, (it, dm))), f32(r.normal(0, s, (it, dm))), f32(r.normal(0, 1 / math.sqrt(it), (dm, it)))]


def tf_words(c, b, l, dm, nh, nkv, hd, it, window):
    for k, v in (("B", b), ("L", l), ("DM", dm), ("NH", nh), ("NKV", nkv), ("HD", hd), ("IT", it),
                 ("WINDOW", window)):
        c.word(k, v)
    return c.items(b)


TF_SHAPES = [  # name, B, L, DM, NH, NKV, HD, IT, WINDOW, L1
    ("mha", 2, 6, 32, 2, 2, 16, 40, 0, 0),
    ("gqa", 2, 9, 16, 4, 1, 4, 24, 0, 0),
    ("window", 2, 9, 16, 2, 1, 8, 24, 3, 0),
    ("one_token", 3, 1, 16, 2, 1, 8, 24, 0, 0),
    ("one_row_long", 1, 20, 16, 2, 2, 8, 24, 0, 0),
    ("carried_5_3", 2, 8, 16, 2, 1, 8, 24, 0, 5),
    ("carried_decode", 2, 6, 16, 4, 2, 4, 24, 0, 5),
]


def gen_transformer():
    fix = fx("TransformerBlock", f"{TORCH} float64 transcription of transformers LlamaDecoderLayer.forward (eager "
             "attention, RoPE theta 10000, RMSNorm eps 1e-6, SwiGLU; autograd for the backward)",
             "mojolearn.TransformerBlock(weights, n_heads, n_kv_heads, head_dim, window); forward(x) / "
             "forward(x, state) then forward(x2, state); backward(x, dy)")
    r = rng("transformer")
    for name, b, l, dm, nh, nkv, hd, it, window, l1 in TF_SHAPES:
        w = tf_weights(r, dm, nh, nkv, hd, it)
        x = f32(r.normal(0, 1, (b, l, dm)))
        c = tf_words(fix.case(name).op("TF_FWD"), b, l, dm, nh, nkv, hd, it, window).word("L1", l1)
        c.input(x, 0)
        for piece in w:
            c.input(piece, 0)
        wt = [t64(p) for p in w]
        y, _, _ = llama_block(t64(x), wt, nh, nkv, hd, window)
        if l1 > 0:  # the carried form: the same rows, the second call reading the first's cache
            y1, k1, v1 = llama_block(t64(x[:, :l1]), wt, nh, nkv, hd, window)
            y2, _, _ = llama_block(t64(x[:, l1:]), wt, nh, nkv, hd, window, l1, k1, v1)
            ycat = torch.cat((y1, y2), dim=1)
            assert torch.allclose(ycat, y, atol=1e-12), "carried rows differ from the whole forward"
        yn = y.detach().numpy()
        c.output(yn, 1, 1e-4, 2e-5 * (amax(yn) + 1))
        c.why("float32 GEMM folds of DM / IT products, softmax and rsqrt against float64: within 1e-4 relative plus"
              " 2e-5 of the output scale")
    for name, b, l, dm, nh, nkv, hd, it, window in [("bwd_mha", 2, 6, 16, 2, 2, 8, 24, 0),
                                                     ("bwd_gqa_window", 2, 7, 16, 4, 2, 4, 24, 3)]:
        w = tf_weights(r, dm, nh, nkv, hd, it)
        x = f32(r.normal(0, 1, (b, l, dm)))
        dy = f32(r.normal(0, 1, (b, l, dm)))
        c = tf_words(fix.case(name).op("TF_BWD"), b, l, dm, nh, nkv, hd, it, window)
        c.input(x, 0)
        for piece in w:
            c.input(piece, 0)
        c.input(dy, 0)
        xt = t64(x, True)
        wt = [t64(p, True) for p in w]
        y, _, _ = llama_block(xt, wt, nh, nkv, hd, window)
        y.backward(t64(dy))
        for g in [xt.grad] + [p.grad for p in wt]:
            gn = g.numpy()
            c.output(gn, 1, 1e-3, 1e-4 * (amax(gn) + 1e-3))
        c.why("float32 backward folds over rows and sequence positions against float64 autograd: within 1e-3"
              " relative plus 1e-4 of each gradient's scale")
    return fix


# ---------------------------------------------------------------------------------------------------------------
# Mamba1Block: transformers MambaBlock / MambaMixer.slow_forward
# ---------------------------------------------------------------------------------------------------------------

def mamba1_block(x, w, conv0, h0):
    """x (B, L, DM); conv0 (B, di, 4) pre-conv inputs of the 4 previous positions (oldest first); h0 (B, di, 16)."""
    nw, win, cw, cb, wx, wdt, bdt, alog, dsk, wout = w
    b, l, dm = x.shape
    di = 2 * dm
    r = wdt.shape[1]
    hs = rms(x, nw, 1e-5)
    xz = hs @ win.T
    xi, z = xz[..., :di], xz[..., di:]
    seq = torch.cat((conv0, xi.transpose(1, 2)), dim=2)  # (B, di, 4 + L)
    conv = torch.stack([cb + sum(cw[:, k] * seq[:, :, t + 1 + k] for k in range(4)) for t in range(l)], dim=2)
    xc = F.silu(conv)  # (B, di, L)
    xct = xc.transpose(1, 2)  # (B, L, di)
    p = xct @ wx.T
    dt, bm, cm = p[..., :r], p[..., r:r + 16], p[..., r + 16:]
    dt = F.softplus(dt @ wdt.T + bdt)  # (B, L, di)
    a = -torch.exp(alog)  # (di, 16)
    h = h0
    ys = []
    for t in range(l):
        h = torch.exp(dt[:, t, :, None] * a) * h + dt[:, t, :, None] * bm[:, t, None, :] * xct[:, t, :, None]
        ys.append((h * cm[:, t, None, :]).sum(-1) + dsk * xct[:, t])
    y = torch.stack(ys, dim=1) * F.silu(z)
    return x + y @ wout.T, seq[:, :, -4:], h


def m1_weights(r, dm):
    di, rk = 2 * dm, (dm + 15) // 16
    dt = np.exp(r.uniform(math.log(1e-3), math.log(1e-1), di))
    return [f32(r.normal(1.0, 0.2, dm)), f32(r.normal(0, 1 / math.sqrt(dm), (2 * di, dm))),
            f32(r.normal(0, 0.5, (di, 4))), f32(r.normal(0, 0.2, di)),
            f32(r.normal(0, 1 / math.sqrt(di), (rk + 32, di))), f32(r.normal(0, 1 / math.sqrt(rk), (di, rk))),
            f32(dt + np.log(-np.expm1(-dt))), f32(np.log(np.tile(np.arange(1, 17, dtype=np.float64), (di, 1))
                                                         * r.uniform(0.5, 1.5, (di, 16)))),
            f32(r.normal(1.0, 0.2, di)), f32(r.normal(0, 1 / math.sqrt(di), (dm, di)))]


def gen_mamba1():
    fix = fx("Mamba1Block", f"{TORCH} float64 transcription of transformers MambaBlock.forward / "
             "MambaMixer.slow_forward (d_state 16, d_conv 4, expand 2, RMSNorm eps 1e-5; autograd for the backward)",
             "mojolearn.Mamba1Block(weights); forward(x, state) with state's conv window and ssm state; "
             "backward(x, dy)")
    r = rng("mamba1")
    for name, b, l, dm, carried in [("fresh", 2, 6, 16, False), ("carried_state", 2, 5, 16, True),
                                    ("one_token_step", 3, 1, 16, True), ("wide_rank2", 1, 9, 32, False),
                                    ("long_fresh", 1, 20, 16, False)]:
        w = m1_weights(r, dm)
        di = 2 * dm
        x = f32(r.normal(0, 1, (b, l, dm)))
        conv0 = f32(r.normal(0, 1, (b, di, 4))) if carried else np.zeros((b, di, 4))
        h0 = f32(r.normal(0, 0.5, (b, di, 16))) if carried else np.zeros((b, di, 16))
        c = fix.case(name).op("M1_FWD").word("B", b).word("L", l).word("DM", dm).items(b)
        c.input(x, 0)
        for piece in w:
            c.input(piece, 0)
        c.input(conv0, 0).input(h0, 0)
        y, cw, h = mamba1_block(t64(x), [t64(p) for p in w], t64(conv0), t64(h0))
        yn, cn, hn = y.numpy(), cw.numpy(), h.numpy()
        c.output(yn, 1, 1e-4, 2e-5 * (amax(yn) + 1))
        c.output(cn, 1, 0.0, 2e-6 * (amax(cn) + 1))
        c.output(hn, 1, 1e-4, 2e-5 * (amax(hn) + 1))
        c.why("float32 in_proj / x_proj / out_proj folds, the exp / softplus seams and the scan against float64:"
              " y and h within 1e-4 relative plus 2e-5 of their scale; the conv window is copied input words")
    for name, b, l, dm in [("bwd", 2, 5, 16), ("bwd_one_row", 1, 8, 16)]:
        w = m1_weights(r, dm)
        x = f32(r.normal(0, 1, (b, l, dm)))
        dy = f32(r.normal(0, 1, (b, l, dm)))
        c = fix.case(name).op("M1_BWD").word("B", b).word("L", l).word("DM", dm).items(b)
        c.input(x, 0)
        for piece in w:
            c.input(piece, 0)
        c.input(dy, 0)
        xt = t64(x, True)
        wt = [t64(p, True) for p in w]
        y, _, _ = mamba1_block(xt, wt, torch.zeros(b, 2 * dm, 4, dtype=D), torch.zeros(b, 2 * dm, 16, dtype=D))
        y.backward(t64(dy))
        for g in [xt.grad] + [p.grad for p in wt]:
            gn = g.numpy()
            c.output(gn, 1, 1e-3, 1e-4 * (amax(gn) + 1e-3))
        c.why("float32 backward through the scan (a reverse recurrence) against float64 autograd: within 1e-3"
              " relative plus 1e-4 of each gradient's scale")
    return fix


# ---------------------------------------------------------------------------------------------------------------
# Mamba2Block: transformers Mamba2Mixer.torch_forward at n_groups 1
# ---------------------------------------------------------------------------------------------------------------

N2, P2 = 128, 64


def mamba2_block(x, w, lo, hi, conv0=None, h0=None):
    bn, win, cw, cb, dtb, alog, dsk, gn, wout = w
    b, l, dm = x.shape
    di = 2 * dm
    nh = di // P2
    cd = di + 2 * N2
    hs = rms(x, bn, 1e-5)
    pr = hs @ win.T
    z, xbc, dtr = pr[..., :di], pr[..., di:di + cd], pr[..., di + cd:]
    if conv0 is None:
        conv0 = torch.zeros(b, cd, 4, dtype=D)
    seq = torch.cat((conv0, xbc.transpose(1, 2)), dim=2)
    conv = torch.stack([cb + sum(cw[:, k] * seq[:, :, t + 1 + k] for k in range(4)) for t in range(l)], dim=1)
    xbc = F.silu(conv)  # (B, L, cd)
    xs = xbc[..., :di].view(b, l, nh, P2)
    bm, cm = xbc[..., di:di + N2], xbc[..., di + N2:]
    dt = torch.clamp(F.softplus(dtr + dtb), lo, hi)  # (B, L, nh)
    a = -torch.exp(alog)
    h = torch.zeros(b, nh, P2, N2, dtype=D) if h0 is None else h0
    ys = []
    for t in range(l):
        da = torch.exp(dt[:, t] * a)  # (B, nh)
        h = da[:, :, None, None] * h + (dt[:, t, :, None] * xs[:, t])[..., None] * bm[:, t, None, None, :]
        ys.append((h * cm[:, t, None, None, :]).sum(-1) + dsk[:, None] * xs[:, t])
    y = torch.stack(ys, dim=1).reshape(b, l, di)
    g = y * F.silu(z)
    g = gn * (g * torch.rsqrt((g * g).mean(-1, keepdim=True) + 1e-5))
    return x + g @ wout.T, seq[:, :, -4:], h


def m2_weights(r, dm):
    di = 2 * dm
    nh = di // P2
    cd = di + 2 * N2
    dt = np.exp(r.uniform(math.log(1e-3), math.log(1e-1), nh))
    return [f32(r.normal(1.0, 0.2, dm)), f32(r.normal(0, 1 / math.sqrt(dm), (2 * di + 2 * N2 + nh, dm))),
            f32(r.normal(0, 0.5, (cd, 4))), f32(r.normal(0, 0.2, cd)), f32(dt + np.log(-np.expm1(-dt))),
            f32(np.log(r.uniform(1, 16, nh))), f32(r.normal(1.0, 0.2, nh)), f32(r.normal(1.0, 0.2, di)),
            f32(r.normal(0, 1 / math.sqrt(di), (dm, di)))]


def gen_mamba2():
    fix = fx("Mamba2Block", f"{TORCH} float64 transcription of transformers Mamba2Mixer.torch_forward at n_groups 1 "
             "(d_state 128, head_dim 64, d_conv 4, expand 2, gated RMSNorm eps 1e-5) inside the block's RMSNorm and "
             "residual; the recurrence token by token; autograd for the backward",
             "mojolearn.Mamba2Block(weights, dt_limit); forward(x) / forward(x, state) twice; backward(x, dy)")
    r = rng("mamba2")
    inf = float("inf")
    for name, b, l, dm, l1, lo, hi, with_h in [("fresh", 1, 6, 32, 0, 0.0, inf, True),
                                               ("dt_limit", 1, 5, 32, 0, 0.004, 0.03, False),
                                               ("carried_decode", 1, 5, 32, 4, 0.0, inf, False)]:
        w = m2_weights(r, dm)
        x = f32(r.normal(0, 1, (b, l, dm)))
        c = fix.case(name).op("M2_FWD").word("B", b).word("L", l).word("DM", dm).word("L1", l1)
        c.float("DT_LO", lo).float("DT_HI", hi).items(b)
        c.input(x, 0)
        for piece in w:
            c.input(piece, 0)
        y, _, h = mamba2_block(t64(x), [t64(p) for p in w], lo, hi)
        if l1 > 0:
            wt = [t64(p) for p in w]
            y1, cw1, h1 = mamba2_block(t64(x[:, :l1]), wt, lo, hi)
            y2, _, h2 = mamba2_block(t64(x[:, l1:]), wt, lo, hi, cw1, h1)
            assert torch.allclose(torch.cat((y1, y2), 1), y, atol=1e-12) and torch.allclose(h2, h, atol=1e-12)
        yn, hn = y.numpy(), h.numpy()
        c.output(yn, 1, 1e-4, 2e-5 * (amax(yn) + 1))
        # the state is 8192 words a row: compared on the fresh case to keep the file small (the carried case's
        # decode token reads it)
        if with_h:
            c.output(hn, 1, 1e-4, 2e-5 * (amax(hn) + 1))
        c.why("float32 projections, the chunked SSD's segment sums and exp against the float64 token recurrence: y and"
              " the final state within 1e-4 relative plus 2e-5 of their scale")
    for name, b, l, dm, lo, hi in [("bwd", 1, 5, 32, 0.0, inf)]:
        w = m2_weights(r, dm)
        x = f32(r.normal(0, 1, (b, l, dm)))
        dy = f32(r.normal(0, 1, (b, l, dm)))
        c = fix.case(name).op("M2_BWD").word("B", b).word("L", l).word("DM", dm)
        c.float("DT_LO", lo).float("DT_HI", hi).items(b)
        c.input(x, 0)
        for piece in w:
            c.input(piece, 0)
        c.input(dy, 0)
        xt = t64(x, True)
        wt = [t64(p, True) for p in w]
        y, _, _ = mamba2_block(xt, wt, lo, hi)
        y.backward(t64(dy))
        for g in [xt.grad] + [p.grad for p in wt]:
            gn_ = g.numpy()
            c.output(gn_, 1, 1e-3, 1e-4 * (amax(gn_) + 1e-3))
        c.why("float32 backward through the chunked SSD against float64 autograd: within 1e-3 relative plus 1e-4 of"
              " each gradient's scale")
    return fix


# ---------------------------------------------------------------------------------------------------------------
# Sequential: torch.nn.Sequential of Linear and activations, MSELoss, torch.optim.SGD / Adam
# ---------------------------------------------------------------------------------------------------------------

def seq_model(arch, f, h, o):
    acts = [(torch.nn.ReLU(),), (torch.nn.Tanh(), torch.nn.Sigmoid())][arch]
    layers = [torch.nn.Linear(f, h), acts[0], torch.nn.Linear(h, o)] + list(acts[1:])
    return torch.nn.Sequential(*layers).to(D)


def seq_params(r, f, h, o):
    """Mojolearn's flat parameter vector: per Linear its weight (in, out) row-major, then its bias."""
    return f32(np.concatenate([r.normal(0, 1 / math.sqrt(f), f * h), r.normal(0, 0.1, h),
                               r.normal(0, 1 / math.sqrt(h), h * o), r.normal(0, 0.1, o)]))


def seq_load(model, flat, f, h, o):
    lin = [m for m in model if isinstance(m, torch.nn.Linear)]
    at = 0
    with torch.no_grad():
        for m, (i, k) in zip(lin, [(f, h), (h, o)]):
            m.weight.copy_(t64(flat[at:at + i * k]).view(i, k).T)
            at += i * k
            m.bias.copy_(t64(flat[at:at + k]))
            at += k


def seq_flat(model):
    out = []
    for m in model:
        if isinstance(m, torch.nn.Linear):
            out += [m.weight.detach().T.reshape(-1), m.bias.detach()]
    return torch.cat(out).numpy()


def gen_sequential():
    fix = fx("Sequential", f"{TORCH} torch.nn.Sequential(Linear, ReLU | Tanh, Linear[, Sigmoid]) in float64, "
             "torch.nn.MSELoss (mean over every element), torch.optim.SGD / torch.optim.Adam (lr, betas 0.9 / 0.999, "
             "eps 1e-8), one full batch a step",
             "mojolearn.Sequential().linear(H).relu().linear(O) (or tanh ... sigmoid).compile(loss='mse', optimizer, "
             "lr); predict(X) from planted parameters; fit(X, y, epochs, batch_size=rows, shuffle=False, "
             "resume=True) from planted parameters (loss_curve_, the parameters)")
    r = rng("sequential")
    for name, arch, rows, f, h, o in [("predict_relu", 0, 7, 5, 8, 3), ("predict_tanh_sigmoid", 1, 6, 4, 6, 2),
                                      ("predict_one_row", 0, 1, 3, 4, 1)]:
        p = seq_params(r, f, h, o)
        x = f32(r.normal(0, 1, (rows, f)))
        c = fix.case(name).op("SEQ_PRED").word("ROWS", rows).word("F", f).word("ARCH", arch).word("H", h)
        c.word("O", o).items(rows).input(x, 0).input(p, 0)
        m = seq_model(arch, f, h, o)
        seq_load(m, p, f, h, o)
        with torch.no_grad():
            y = m(t64(x)).numpy()
        c.output(y, 1, 1e-5, 1e-6 * (amax(y) + 1))
        c.why("two float32 GEMMs of F / H products and the activation against float64: within 1e-5 relative plus"
              " 1e-6 of the output scale")
    for name, arch, rows, f, h, o, opt, epochs, lr in [("sgd_relu", 0, 12, 5, 8, 2, 0, 3, 0.05),
                                                       ("adam_relu", 0, 10, 4, 6, 1, 1, 3, 0.01),
                                                       ("adam_tanh_sigmoid", 1, 9, 3, 5, 2, 1, 2, 0.02)]:
        p = seq_params(r, f, h, o)
        x = f32(r.normal(0, 1, (rows, f)))
        yv = f32(r.normal(0, 1, (rows, o)) if arch == 0 else r.uniform(0, 1, (rows, o)))
        c = fix.case(name).op("SEQ_FIT").word("ROWS", rows).word("F", f).word("ARCH", arch).word("H", h)
        c.word("O", o).word("OPT", opt).word("EPOCHS", epochs).float("LR", lr).items(rows)
        c.input(x, 0).input(p, 0).input(yv, 0)
        m = seq_model(arch, f, h, o)
        seq_load(m, p, f, h, o)
        optim = (torch.optim.SGD(m.parameters(), lr=lr) if opt == 0 else
                 torch.optim.Adam(m.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8))
        curve = []
        for _ in range(epochs):
            optim.zero_grad()
            loss = F.mse_loss(m(t64(x)), t64(yv))
            loss.backward()
            optim.step()
            curve.append(loss.item())
        pn = seq_flat(m)
        step = lr * epochs if opt == 1 else lr * epochs * 2.0
        c.output(pn, 1, 1e-5, 2e-3 * step + 1e-6)
        c.output(curve, 1, 1e-5, 1e-7)
        c.why("float32 forward, backward and update against float64: the parameters within 2e-3 of the steps' size"
              " (Adam's normalised step amplifies the float32 gradient's last bits) plus 1e-5 relative; each epoch's"
              " loss (taken before its step) within 1e-5 relative")
    return fix


BUILDERS = [gen_transformer, gen_mamba1, gen_mamba2, gen_sequential]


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
    with ProcessPoolExecutor(max_workers=max(1, min(jobs, len(BUILDERS)))) as pool:
        fixtures = list(pool.map(build, BUILDERS))
    differ = write_family(FAMILY, fixtures, write)
    sys.exit(1 if differ and not write else 0)


if __name__ == "__main__":
    main()
