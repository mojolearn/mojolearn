#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Parity audit E (chunk 7): the float64 contract reference of one TransformerBlock call (forward and the reverse-mode
gradients), pinned as a fixture so python_capi/tests/test_parity_transformer.py compares the public TransformerBlock
with stored numbers and never computes one (AGENTS.md "Testing is in Mojo": a reference is a stored fixture).

    python3 -I tools/oracle/gen_parity_transformer.py [--write]

Without --write it reports whether src/checks/native_tests/fixtures/parity_transformer/reference.json differs from what
it would write (exit 1 when it does); with --write it rewrites it. Nothing here is imported by a test or by the product.

Reference: the old test bindings/mojolearn/tests/test_transformer_surface.py at e8b04101e1^, its float64 transcription
of transformer/IDENTICAL_TRANSFORMER_CONTRACT.md sections 2-5 (`_ref_block`, `_ref_block_grads`, copied unchanged
below) and its data stream (seed 0x54726E73 for the weights and inputs, 0x42776421 for the backward), case by case:
- "A": d_model 32, 2 heads, 1 kv head, head_dim 16, intermediate 64; x (2, 4, 32); y; rtol 1e-5, atol 1e-6.
- "B": the same with 2 kv heads and intermediate 300 (the ragged down_proj); rtol 1e-5, atol 1e-6.
- "window": config A's weights, window 3, x (2, 8, 32); rtol 1e-5, atol 1e-6.
- "backward0", "backward3": config A, window 0 / 3, x and dy (2, 8, 32); the gradients of x and the nine weights;
  rtol 1e-4, atol 1e-5.
Before writing, the gradient oracle is checked against central differences on six coordinates (worst relative error
under 1e-5), as the old test did. The weights and inputs are written into the fixture (no random stream is shared).

Parallel plan: five small float64 cases (milliseconds each); one process, under the size where splitting pays. Serial
by nature at this size, so it gets no rented host.
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "src", "checks", "native_tests", "fixtures", "parity_transformer", "reference.json")

W_NAMES = ("input_layernorm.weight", "post_attention_layernorm.weight", "q_proj.weight", "k_proj.weight",
           "v_proj.weight", "o_proj.weight", "gate_proj.weight", "up_proj.weight", "down_proj.weight")

_MASK_FILL = -3.4028234663852886e+38
_RMS_EPS = 1e-6
_ROPE_THETA = 10000.0


def _uniform(rng, shape, lo, hi):
    return (lo + (hi - lo) * rng.random(shape)).astype(np.float32)


def _weights(rng, dm, n_heads, n_kv, head_dim, it):
    qw, kw = n_heads * head_dim, n_kv * head_dim
    s_in = float(dm) ** -0.5
    s_it = float(it) ** -0.5
    return {
        "input_layernorm.weight": _uniform(rng, (dm,), 0.5, 1.5),
        "post_attention_layernorm.weight": _uniform(rng, (dm,), 0.5, 1.5),
        "q_proj.weight": _uniform(rng, (qw, dm), -s_in, s_in),
        "k_proj.weight": _uniform(rng, (kw, dm), -s_in, s_in),
        "v_proj.weight": _uniform(rng, (kw, dm), -s_in, s_in),
        "o_proj.weight": _uniform(rng, (dm, qw), -s_in, s_in),
        "gate_proj.weight": _uniform(rng, (it, dm), -s_in, s_in),
        "up_proj.weight": _uniform(rng, (it, dm), -s_in, s_in),
        "down_proj.weight": _uniform(rng, (dm, it), -s_it, s_it),
    }


def _ref_rms(x, w, eps=_RMS_EPS):
    var = np.mean(x * x, axis=-1, keepdims=True)
    return x * (1.0 / np.sqrt(var + eps)) * w


def _ref_rope_tables(head_dim, p_max, theta=_ROPE_THETA):
    half = head_dim // 2
    i = np.arange(half, dtype=np.float64)
    inv_freq = 1.0 / (theta ** (2.0 * i / head_dim))
    pos = np.arange(p_max, dtype=np.float64)[:, None]
    ang = pos * inv_freq[None, :]
    return np.cos(ang), np.sin(ang)


def _ref_rope_apply(v, cos_t, sin_t, positions):
    half = v.shape[-1] // 2
    c = cos_t[positions][:, None, :]
    s = sin_t[positions][:, None, :]
    cos_full = np.concatenate([c, c], axis=-1)
    sin_full = np.concatenate([s, s], axis=-1)
    rh = np.concatenate([-v[..., half:], v[..., :half]], axis=-1)
    return v * cos_full + rh * sin_full


def _ref_mask(l, window):
    positions = np.arange(l)
    visible = positions[None, :] <= positions[:, None]
    if window > 0:
        visible &= positions[None, :] > positions[:, None] - window
    return np.where(visible, 0.0, _MASK_FILL)


def _ref_block(w, x, n_heads, n_kv, head_dim, window=0):
    x = np.asarray(x, dtype=np.float64)
    b, l, dm = x.shape
    n_rep = n_heads // n_kv
    scale = float(head_dim) ** -0.5
    cos_t, sin_t = _ref_rope_tables(head_dim, l)
    positions = np.arange(l)
    w64 = {k: np.asarray(v, dtype=np.float64) for k, v in w.items()}
    y = np.empty_like(x)
    for bb in range(b):
        h_in = x[bb]
        n1 = _ref_rms(h_in, w64["input_layernorm.weight"])
        q = (n1 @ w64["q_proj.weight"].T).reshape(l, n_heads, head_dim)
        k = (n1 @ w64["k_proj.weight"].T).reshape(l, n_kv, head_dim)
        v = (n1 @ w64["v_proj.weight"].T).reshape(l, n_kv, head_dim)
        q = _ref_rope_apply(q, cos_t, sin_t, positions)
        k = _ref_rope_apply(k, cos_t, sin_t, positions)
        ctx = np.empty((l, n_heads, head_dim))
        for h in range(n_heads):
            kvh = h // n_rep
            scores = (q[:, h, :] @ k[:, kvh, :].T) * scale
            masked = scores + _ref_mask(l, window)
            m = masked.max(axis=-1, keepdims=True)
            e = np.exp(masked - m)
            wgt = e / e.sum(axis=-1, keepdims=True)
            ctx[:, h, :] = wgt @ v[:, kvh, :]
        attn = ctx.reshape(l, n_heads * head_dim) @ w64["o_proj.weight"].T
        r1 = h_in + attn
        n2 = _ref_rms(r1, w64["post_attention_layernorm.weight"])
        g = n2 @ w64["gate_proj.weight"].T
        u = n2 @ w64["up_proj.weight"].T
        silu = g / (1.0 + np.exp(-g))
        y[bb] = r1 + (silu * u) @ w64["down_proj.weight"].T
    return y


def _ref_rms_bwd(x, g, dn):
    dm = x.shape[-1]
    var = np.mean(x * x, axis=-1, keepdims=True)
    r = 1.0 / np.sqrt(var + _RMS_EPS)
    dg = np.sum(dn * (x * r), axis=0)
    dh = dn * g
    dr = np.sum(dh * x, axis=-1, keepdims=True)
    dvar = dr * (-0.5) * r ** 3
    return dh * r + dvar * 2.0 * x / dm, dg


def _ref_rope_bwd(d, cos_t, sin_t, positions):
    half = d.shape[-1] // 2
    c = cos_t[positions][:, None, :]
    sn = sin_t[positions][:, None, :]
    cos_full = np.concatenate([c, c], axis=-1)
    sin_full = np.concatenate([sn, sn], axis=-1)
    z = d * sin_full
    return d * cos_full + np.concatenate([z[..., half:], -z[..., :half]], axis=-1)


def _ref_block_grads(w, x, dy, n_heads, n_kv, head_dim, window=0):
    x = np.asarray(x, dtype=np.float64)
    dy = np.asarray(dy, dtype=np.float64)
    b, l, dm = x.shape
    n_rep = n_heads // n_kv
    scale = float(head_dim) ** -0.5
    cos_t, sin_t = _ref_rope_tables(head_dim, l)
    positions = np.arange(l)
    w64 = {k: np.asarray(v, dtype=np.float64) for k, v in w.items()}
    gw = {k: np.zeros_like(v) for k, v in w64.items()}
    gx = np.zeros_like(x)
    mask = _ref_mask(l, window)
    for bb in range(b):
        h_in = x[bb]
        n1 = _ref_rms(h_in, w64["input_layernorm.weight"])
        q0 = (n1 @ w64["q_proj.weight"].T).reshape(l, n_heads, head_dim)
        k0 = (n1 @ w64["k_proj.weight"].T).reshape(l, n_kv, head_dim)
        v = (n1 @ w64["v_proj.weight"].T).reshape(l, n_kv, head_dim)
        q = _ref_rope_apply(q0, cos_t, sin_t, positions)
        k = _ref_rope_apply(k0, cos_t, sin_t, positions)
        ctx = np.empty((l, n_heads, head_dim))
        probs = []
        for h in range(n_heads):
            kvh = h // n_rep
            masked = (q[:, h, :] @ k[:, kvh, :].T) * scale + mask
            m = masked.max(axis=-1, keepdims=True)
            e = np.exp(masked - m)
            pr = e / e.sum(axis=-1, keepdims=True)
            probs.append(pr)
            ctx[:, h, :] = pr @ v[:, kvh, :]
        cflat = ctx.reshape(l, n_heads * head_dim)
        attn = cflat @ w64["o_proj.weight"].T
        r1 = h_in + attn
        n2 = _ref_rms(r1, w64["post_attention_layernorm.weight"])
        g = n2 @ w64["gate_proj.weight"].T
        u = n2 @ w64["up_proj.weight"].T
        sg = 1.0 / (1.0 + np.exp(-g))
        silu = g * sg
        mm = silu * u
        d_out = dy[bb]
        d_r1 = d_out.copy()
        d_m = d_out @ w64["down_proj.weight"]
        gw["down_proj.weight"] += d_out.T @ mm
        d_silu = d_m * u
        d_u = d_m * silu
        d_g = d_silu * (sg * (1.0 + g * (1.0 - sg)))
        gw["gate_proj.weight"] += d_g.T @ n2
        gw["up_proj.weight"] += d_u.T @ n2
        d_n2 = d_g @ w64["gate_proj.weight"] + d_u @ w64["up_proj.weight"]
        d_r1_n, dg2 = _ref_rms_bwd(r1, w64["post_attention_layernorm.weight"], d_n2)
        gw["post_attention_layernorm.weight"] += dg2
        d_r1 += d_r1_n
        d_attn = d_r1
        gw["o_proj.weight"] += d_attn.T @ cflat
        d_c = (d_attn @ w64["o_proj.weight"]).reshape(l, n_heads, head_dim)
        d_q = np.zeros_like(q)
        d_k = np.zeros_like(k)
        d_v = np.zeros_like(v)
        for h in range(n_heads):
            kvh = h // n_rep
            pr = probs[h]
            d_p = d_c[:, h, :] @ v[:, kvh, :].T
            d_v[:, kvh, :] += pr.T @ d_c[:, h, :]
            d_s = pr * (d_p - np.sum(d_p * pr, axis=-1, keepdims=True))
            d_s *= scale
            d_q[:, h, :] = d_s @ k[:, kvh, :]
            d_k[:, kvh, :] += d_s.T @ q[:, h, :]
        d_q0 = _ref_rope_bwd(d_q, cos_t, sin_t, positions).reshape(l, -1)
        d_k0 = _ref_rope_bwd(d_k, cos_t, sin_t, positions).reshape(l, -1)
        d_v0 = d_v.reshape(l, -1)
        gw["q_proj.weight"] += d_q0.T @ n1
        gw["k_proj.weight"] += d_k0.T @ n1
        gw["v_proj.weight"] += d_v0.T @ n1
        d_n1 = d_q0 @ w64["q_proj.weight"] + d_k0 @ w64["k_proj.weight"] + d_v0 @ w64["v_proj.weight"]
        d_x_n, dg1 = _ref_rms_bwd(h_in, w64["input_layernorm.weight"], d_n1)
        gw["input_layernorm.weight"] += dg1
        gx[bb] = d_r1 + d_x_n
    out = {"x": gx}
    out.update(gw)
    return out


def _check_oracle(wa, win):
    """The gradient oracle against central differences on six coordinates (the old test's own check)."""
    rng_b = np.random.default_rng(0x42776421)
    xb = _uniform(rng_b, (1, 3, 32), -1.0, 1.0).astype(np.float64)
    dyb = _uniform(rng_b, (1, 3, 32), -1.0, 1.0).astype(np.float64)
    dyb = _uniform(rng_b, (1, 3, 32), -1.0, 1.0).astype(np.float64)
    ref = _ref_block_grads(wa, xb, dyb, 2, 1, 16, win)
    eps, worst = 1e-6, 0.0
    for idx in [(0, 0, 3), (0, 1, 17), (0, 2, 30)]:
        xp = xb.copy()
        xp[idx] += eps
        xm = xb.copy()
        xm[idx] -= eps
        fd = (np.sum(_ref_block(wa, xp, 2, 1, 16, win) * dyb) - np.sum(_ref_block(wa, xm, 2, 1, 16, win) * dyb)) / (
            2 * eps)
        worst = max(worst, abs(fd - ref["x"][idx]) / (1e-6 + abs(fd)))
    for name, idx in [("q_proj.weight", (5, 7)), ("down_proj.weight", (2, 40)), ("input_layernorm.weight", (9,))]:
        wp = dict(wa)
        a64 = wa[name].astype(np.float64).copy()
        a64[idx] += eps
        wp[name] = a64
        wm = dict(wa)
        b64 = wa[name].astype(np.float64).copy()
        b64[idx] -= eps
        wm[name] = b64
        fd = (np.sum(_ref_block(wp, xb, 2, 1, 16, win) * dyb) - np.sum(_ref_block(wm, xb, 2, 1, 16, win) * dyb)) / (
            2 * eps)
        worst = max(worst, abs(fd - ref[name][idx]) / (1e-6 + abs(fd)))
    if not worst < 1e-5:
        raise SystemExit("the float64 gradient oracle disagrees with central differences: worst rel %.3e" % worst)


def _l(a):
    return np.asarray(a).tolist()


def _w(w):
    return {k: _l(v) for k, v in w.items()}


def build():
    rng = np.random.default_rng(0x54726E73)
    wa = _weights(rng, 32, 2, 1, 16, 64)
    xa = _uniform(rng, (2, 4, 32), -2.0, 2.0)
    out = {"A": {"weights": _w(wa), "n_heads": 2, "n_kv_heads": 1, "window": 0, "x": _l(xa),
                 "y": _l(_ref_block(wa, xa, 2, 1, 16)), "rtol": 1e-5, "atol": 1e-6}}
    wb = _weights(rng, 32, 2, 2, 16, 300)
    xb = _uniform(rng, (2, 4, 32), -2.0, 2.0)
    out["B"] = {"weights": _w(wb), "n_heads": 2, "n_kv_heads": 2, "window": 0, "x": _l(xb),
                "y": _l(_ref_block(wb, xb, 2, 2, 16)), "rtol": 1e-5, "atol": 1e-6}
    _ = _weights(rng, 5, 1, 1, 5, 8)  # the old test's odd-head_dim weights, drawn here to keep the stream
    xw = _uniform(rng, (2, 8, 32), -2.0, 2.0)
    out["window"] = {"weights": _w(wa), "n_heads": 2, "n_kv_heads": 1, "window": 3, "x": _l(xw),
                     "y": _l(_ref_block(wa, xw, 2, 1, 16, 3)), "rtol": 1e-5, "atol": 1e-6}
    _check_oracle(wa, 3)
    rng_b = np.random.default_rng(0x42776421)
    for _ in range(3):  # the oracle check's three draws
        _uniform(rng_b, (1, 3, 32), -1.0, 1.0)
    for win in (0, 3):
        xg = _uniform(rng_b, (2, 8, 32), -2.0, 2.0)
        dyg = _uniform(rng_b, (2, 8, 32), -1.0, 1.0)
        grads = _ref_block_grads(wa, xg, dyg, 2, 1, 16, win)
        out["backward%d" % win] = {"weights": _w(wa), "n_heads": 2, "n_kv_heads": 1, "window": win, "x": _l(xg),
                                   "dy": _l(dyg), "grads": {k: _l(v) for k, v in grads.items()},
                                   "rtol": 1e-4, "atol": 1e-5}
    return out


def main(argv):
    text = json.dumps(build(), sort_keys=True) + "\n"
    old = open(OUT).read() if os.path.exists(OUT) else None
    if "--write" in argv:
        os.makedirs(os.path.dirname(OUT), exist_ok=True)
        with open(OUT, "w") as f:
            f.write(text)
        print("wrote", OUT)
        return 0
    same = old == text
    print("fixture", "up to date" if same else "differs (run with --write)", OUT)
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
