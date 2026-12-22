"""Finite-difference oracle for the recurrent layers' initial- and final-state gradients (lane w642b, PyTorch
alignment N5 defect 9: Session.lstm / gru / rnn differentiate h_0, c_0 and c_n).

An OFFLINE tool: it is never run by a test, verify or the product. It computes, in float64 with NumPy only, the
gradients dL/dh_0 and dL/dc_0 of PyTorch's cells (torch/nn/modules/rnn.py's equations, gate orders i f g o for
the LSTM and r z n for the GRU, h' = n + z (h - n)) by central differences, for

  * the four hand-worked verify cases of src/core/schema/verify_lanes.d/nn_session_torch.json
    (identity.session-torch.rnn-h0-grad, .rnn-h0-grad-reverse, .gru-h0-grad-direct, .lstm-c0-cn-grad), whose
    answers must print as 0.3125, 0.3125, 0.75 and 0.875;
  * the plan's case (docs/plans/PYTORCH_ALIGNMENT_2026-12-21.md N5): an LSTM, 3 steps, batch 2, hidden 4, inputs 3,
    fixed weights, loss = sum(output * S) + sum(c_n * R), for every cell kind and both directions.

    python3 -I tools/oracle/recurrent_initial_state_fd.py [--json out.json]

With --json it writes the plan case's gradients (h_0, c_0 per cell and direction) for a fixture; nothing reads that
file until a check pins it.
"""
import argparse
import json

import numpy as np


def sig(v):
    return 1.0 / (1.0 + np.exp(-v))


def cell_step(kind, x, h, c, wih, whh, bih, bhh):
    """One step of torch's cell: returns (h', c'). x (B, D), h / c (B, H)."""
    gx = x @ wih.T + bih
    gh = h @ whh.T + bhh
    H = h.shape[1]
    if kind == "rnn":
        return np.tanh(gx + gh), c
    if kind == "relu":
        return np.maximum(gx + gh, 0.0), c
    if kind == "gru":
        r = sig(gx[:, :H] + gh[:, :H])
        z = sig(gx[:, H:2 * H] + gh[:, H:2 * H])
        n = np.tanh(gx[:, 2 * H:] + r * gh[:, 2 * H:])
        return n + z * (h - n), c
    a = gx + gh
    i = sig(a[:, :H])
    f = sig(a[:, H:2 * H])
    g = np.tanh(a[:, 2 * H:3 * H])
    o = sig(a[:, 3 * H:])
    c2 = f * c + i * g
    return o * np.tanh(c2), c2


def layer_loss(kind, xs, h0, c0, w, S, R, reverse):
    """loss = sum(output * S) + sum(c_n * R) of one layer over xs (T, B, D); output in time order."""
    T = xs.shape[0]
    h, c = h0, c0
    out = [None] * T
    order = range(T - 1, -1, -1) if reverse else range(T)
    for t in order:
        h, c = cell_step(kind, xs[t], h, c, *w)
        out[t] = h
    loss = float(np.sum(np.stack(out) * S))
    if R is not None:
        loss += float(np.sum(c * R))
    return loss


def fd_grad(fun, v, eps=1e-6):
    g = np.zeros_like(v)
    it = np.nditer(v, flags=["multi_index"])
    for _ in it:
        k = it.multi_index
        p = v.copy()
        m = v.copy()
        p[k] += eps
        m[k] -= eps
        g[k] = (fun(p) - fun(m)) / (2 * eps)
    return g


def gates(kind):
    return {"rnn": 1, "relu": 1, "gru": 3, "lstm": 4}[kind]


def hand_cases():
    one = np.ones((2, 1, 1))
    # rnn-h0-grad and its reverse: weight_ih 0, weight_hh 0.25, biases 0, h_0 0, x ones
    w = (np.zeros((1, 1)), np.array([[0.25]]), np.zeros(1), np.zeros(1))
    for rev in (False, True):
        g = fd_grad(lambda h: layer_loss("rnn", one, h, np.zeros((1, 1)), w, one, None, rev), np.zeros((1, 1)))
        print("rnn-h0-grad%s" % ("-reverse" if rev else ""), g.ravel())
    # gru-h0-grad-direct: every weight 0, h_0 0.5, s ones
    w = (np.zeros((3, 1)), np.zeros((3, 1)), np.zeros(3), np.zeros(3))
    xs = np.array([1.0, -1.0]).reshape(2, 1, 1)
    g = fd_grad(lambda h: layer_loss("gru", xs, h, np.zeros((1, 1)), w, one, None, False), np.full((1, 1), 0.5))
    print("gru-h0-grad-direct", g.ravel())
    # lstm-c0-cn-grad: every weight 0, c_0 0, loss = sum(output) + sum(c_n * 2)
    w = (np.zeros((4, 1)), np.zeros((4, 1)), np.zeros(4), np.zeros(4))
    g = fd_grad(lambda c: layer_loss("lstm", xs, np.zeros((1, 1)), c, w, one, np.full((1, 1), 2.0), False),
                np.zeros((1, 1)))
    print("lstm-c0-cn-grad", g.ravel())


def plan_case():
    T, B, D, H = 3, 2, 3, 4
    rng = np.random.default_rng(20261221)
    xs = rng.uniform(-1, 1, (T, B, D))
    S = rng.uniform(-1, 1, (T, B, H))
    R = rng.uniform(-1, 1, (B, H))
    h0 = rng.uniform(-0.5, 0.5, (B, H))
    c0 = rng.uniform(-0.5, 0.5, (B, H))
    result = {"T": T, "B": B, "D": D, "H": H, "x": xs.ravel().tolist(), "S": S.ravel().tolist(),
              "R": R.ravel().tolist(), "h_0": h0.ravel().tolist(), "c_0": c0.ravel().tolist(), "cases": []}
    for kind in ("rnn", "relu", "gru", "lstm"):
        G = gates(kind)
        w = (rng.uniform(-0.5, 0.5, (G * H, D)), rng.uniform(-0.5, 0.5, (G * H, H)),
             rng.uniform(-0.1, 0.1, G * H), rng.uniform(-0.1, 0.1, G * H))
        rr = R if kind == "lstm" else None
        for rev in (False, True):
            gh = fd_grad(lambda h: layer_loss(kind, xs, h, c0, w, S, rr, rev), h0)
            case = {"cell": kind, "reverse": rev, "weight_ih": w[0].ravel().tolist(),
                    "weight_hh": w[1].ravel().tolist(), "bias_ih": w[2].tolist(), "bias_hh": w[3].tolist(),
                    "grad_h_0": gh.ravel().tolist()}
            if kind == "lstm":
                gc = fd_grad(lambda c: layer_loss(kind, xs, h0, c, w, S, rr, rev), c0)
                case["grad_c_0"] = gc.ravel().tolist()
            result["cases"].append(case)
            print(kind, "reverse" if rev else "forward", "dh_0[0:4]", gh.ravel()[:4])
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    hand_cases()
    res = plan_case()
    if args.json:
        with open(args.json, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
