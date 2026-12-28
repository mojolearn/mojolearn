#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Training behaviour pinned from PyTorch: the loss of every step and the final weights of ten optimizer steps, one
fixture per optimizer and per learning-rate schedule (docs/plans/OPEN_WORK_0.9.2.md B 3 V1; lane w995, 2026-12-28).

    ~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_torch_training.py [--write] [--jobs N]

Without --write it reports which files differ from what it would write (exit 1 when any does); with --write it
rewrites them, each file whole or not at all. torch is called here, offline, ONCE per regeneration, under SETTINGS
(CPU, float32, one thread, deterministic algorithms, no CUDA, a fixed seed); each case is trained a second time in
float64, and the record holds how far the two are apart. Nothing here is imported by a test or by the product.

What is trained. Linear(3, 4), Tanh, Linear(4, 2) under MSELoss (mean), from fixed weights (multiples of 1/16, exact
in float32), on six fixed samples (multiples of 1/8), one full batch a step, no shuffle: ten steps are ten epochs of
the one batch, so `Sequential.loss_curve_` (the mean training loss of every epoch) is the loss of every step, read
before that step's update, as the PyTorch loop below reads it. A schedule steps once an epoch, after the
optimizer's step, as torch's schedulers are stepped.

What it writes, from one table of cases:
  tests/native/fixtures/torch_training/<case>.json   the record of one case: torch's version, the call made, the
                                                     inputs, the ten losses, the final state_dict (float32)
  src/core/schema/verify_lanes.d/nn_training_fixtures.json
                                                     one verify test a case (identity.torch-training.<case>): the
                                                     same model, weights, data, optimizer and schedule through the
                                                     library's C functions, judged against the pinned losses and
                                                     final weights; the trained state is the digest

Tolerance. The library and torch both train in float32 and round in different places: ten steps of a 26-parameter
model at unit scale differ by float32 rounding carried through ten updates (of the order of 1e-6 at unit scale; each
record's `float64_distance` is torch's own, and a case where it reaches a quarter of the tolerance is not written).
5e-5 absolute on a weight and on a loss is above that and far below what a wrong update shows (a missing bias correction, a wrong decay form, a schedule one step off or a default that is
not torch's all move a weight by more than 1e-3 within ten steps).

Parallel. The cases are independent: they run across every core (--jobs, default the machine's cores; each worker
one torch thread). On the laptop pass --jobs 1 when another job is running.
"""
import argparse
import json
import multiprocessing
import os
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

REPO = pathlib.Path(__file__).resolve().parents[2]
FIXTURES = REPO / "tests" / "native" / "fixtures" / "torch_training"
LANES = REPO / "src" / "core" / "schema" / "verify_lanes.d" / "nn_training_fixtures.json"
REGEN = "~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_torch_training.py --write"
STEPS = 10
ATOL = 5e-5
WHY = ("float32 training against torch's float32: rounding carried through ten updates of a 26-parameter model at "
       "unit scale; 5e-5 absolute is well above it and far below a wrong update, schedule or default (>= 1e-3)")

# ---------------------------------------------------------------- the fixed model and data (exact in float32)


def _grid(rows, cols, a, b, m, den):
    """rows x cols numbers ((a i + b j) mod m - m // 2) / den: small, signed, exact in float32."""
    return [[(((a * i + b * j) % m) - m // 2) / den for j in range(cols)] for i in range(rows)]


W0 = _grid(4, 3, 7, 3, 11, 16.0)     # Linear(3, 4).weight (out, in), PyTorch's layout
B0 = [(((5 * i) % 7) - 3) / 16.0 for i in range(4)]
W2 = _grid(2, 4, 5, 9, 13, 16.0)     # Linear(4, 2).weight
B2 = [0.125, -0.25]
X = _grid(6, 3, 3, 5, 9, 8.0)
Y = _grid(6, 2, 4, 7, 5, 8.0)

# ---------------------------------------------------------------- the cases
# name, the optimizer's class and keyword arguments (given to torch and to the library alike; everything else is
# each side's default, which is what the fixture pins), then the schedule's class and arguments or None.
CASES = [
    ("sgd", "SGD", {"lr": 0.1}, None),
    ("sgd-momentum", "SGD", {"lr": 0.1, "momentum": 0.9}, None),
    ("sgd-nesterov", "SGD", {"lr": 0.1, "momentum": 0.9, "nesterov": True}, None),
    ("sgd-weight-decay", "SGD", {"lr": 0.1, "weight_decay": 0.125}, None),
    ("adam", "Adam", {"lr": 0.05}, None),
    ("adam-weight-decay", "Adam", {"lr": 0.05, "weight_decay": 0.125}, None),
    ("adamw", "AdamW", {"lr": 0.05, "weight_decay": 0.125}, None),
    ("rmsprop", "RMSprop", {"lr": 0.01}, None),
    ("rmsprop-momentum", "RMSprop", {"lr": 0.01, "momentum": 0.5}, None),
    ("adagrad", "Adagrad", {"lr": 0.1}, None),
    ("adamax", "Adamax", {"lr": 0.05}, None),
    ("nadam", "NAdam", {"lr": 0.05}, None),
    ("radam", "RAdam", {"lr": 0.05}, None),
    ("adadelta", "Adadelta", {"lr": 1.0}, None),
    ("adam-step-lr", "Adam", {"lr": 0.05}, ("StepLR", {"step_size": 3, "gamma": 0.5})),
    ("adam-exponential-lr", "Adam", {"lr": 0.05}, ("ExponentialLR", {"gamma": 0.75})),
    ("adam-cosine-annealing-lr", "Adam", {"lr": 0.05}, ("CosineAnnealingLR", {"T_max": 10})),
    ("sgd-momentum-step-lr", "SGD", {"lr": 0.1, "momentum": 0.9}, ("StepLR", {"step_size": 3, "gamma": 0.5})),
    ("sgd-multi-step-lr", "SGD", {"lr": 0.1}, ("MultiStepLR", {"milestones": [2, 5], "gamma": 0.5})),
]


#: Every torch setting that could change a number or its order, set in each worker before its first operation and
#: written into every record.
SETTINGS = {
    "dtype": "float32", "device": "cpu", "CUDA_VISIBLE_DEVICES": "", "seed": 0, "num_threads": 1,
    "num_interop_threads": 1, "use_deterministic_algorithms": True, "flush_denormal": False, "mkldnn": False,
    "optimizer_implementation": "foreach=False (torch's single-tensor form)",
}


def start_worker():
    """SETTINGS in this process (a pool's initializer; the interop thread count may be set once a process only)."""
    os.environ["CUDA_VISIBLE_DEVICES"] = SETTINGS["CUDA_VISIBLE_DEVICES"]
    import torch

    torch.set_num_threads(SETTINGS["num_threads"])
    torch.set_num_interop_threads(SETTINGS["num_interop_threads"])
    torch.use_deterministic_algorithms(SETTINGS["use_deterministic_algorithms"])
    torch.set_flush_denormal(SETTINGS["flush_denormal"])
    torch.backends.mkldnn.enabled = SETTINGS["mkldnn"]
    torch.set_default_device(SETTINGS["device"])
    torch.set_default_dtype(torch.float32)


def run_case(case):
    """Ten steps of one case in torch, in float32 (the pinned numbers) and again in float64 (how far float32 rounding
    moves them: the record's `float64_distance`). Returns (name, losses, final state by key, version, distance)."""
    import torch

    losses, state = _train(case, torch.float32)
    losses64, state64 = _train(case, torch.float64)
    pairs = list(zip(losses, losses64)) + [p for k in state for p in zip(state[k], state64[k])]
    return case[0], losses, state, torch.__version__.split("+")[0], max(abs(a - b) for a, b in pairs)


def _train(case, dtype):
    """Ten steps of one case in `dtype`: (the loss of every step, the final state by key)."""
    import torch

    torch.manual_seed(SETTINGS["seed"])
    _name, opt_name, opt_args, sched = case
    model = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Tanh(), torch.nn.Linear(4, 2)).to(dtype)
    with torch.no_grad():
        model[0].weight.copy_(torch.tensor(W0, dtype=dtype))
        model[0].bias.copy_(torch.tensor(B0, dtype=dtype))
        model[2].weight.copy_(torch.tensor(W2, dtype=dtype))
        model[2].bias.copy_(torch.tensor(B2, dtype=dtype))
    x = torch.tensor(X, dtype=dtype)
    y = torch.tensor(Y, dtype=dtype)
    loss_fn = torch.nn.MSELoss(reduction="mean")
    opt = getattr(torch.optim, opt_name)(model.parameters(), foreach=False, **opt_args)
    scheduler = None
    if sched is not None:
        scheduler = getattr(torch.optim.lr_scheduler, sched[0])(opt, **sched[1])
    losses = []
    for _ in range(STEPS):
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(model(x), y)
        loss.backward()
        opt.step()
        if scheduler is not None:
            scheduler.step()
        losses.append(float(loss.detach()))
    state = {k: v.detach().reshape(-1).tolist() for k, v in model.state_dict().items()}
    return losses, state


# ---------------------------------------------------------------- the two outputs


def _value(key, v):
    """One keyword as the verify test's value word."""
    if isinstance(v, bool):
        return {"key": key, "kind": "bool", "integer": 1 if v else 0}
    if isinstance(v, int):
        return {"key": key, "kind": "int", "integer": v}
    if isinstance(v, (list, tuple)):
        return {"key": key, "kind": "integers", "integers": list(v)}
    return {"key": key, "kind": "float", "number": v}


def _flat(rows):
    return [v for row in rows for v in row]


def _spelled(cls, args):
    return cls + "(" + ", ".join(f"{k}={v!r}" for k, v in args.items()) + ")"


def lane_of(index, case, losses, state, torch_version):
    """The verify test of one case: the model, weights, data, optimizer and schedule through the C functions."""
    name, opt_name, opt_args, sched = case
    n = index + 1
    calls = [
        {"method": "linear", "values": [_value("out_features", 4)]},
        {"method": "tanh"},
        {"method": "linear", "values": [_value("out_features", 2)]},
        {"method": "load_state_dict", "named_arrays": True, "arrays": [
            {"key": "0.weight", "dtype": "F32", "shape": [4, 3], "data": _flat(W0)},
            {"key": "0.bias", "dtype": "F32", "shape": [4], "data": B0},
            {"key": "2.weight", "dtype": "F32", "shape": [2, 4], "data": _flat(W2)},
            {"key": "2.bias", "dtype": "F32", "shape": [2], "data": B2}]},
        {"make": "MSELoss", "as": f"$cfg_loss_{n}"},
        {"make": opt_name, "values": [_value(k, v) for k, v in opt_args.items()], "as": f"$cfg_opt_{n}"},
    ]
    configure = [{"key": "loss", "ref": f"$cfg_loss_{n}"}, {"key": "optimizer", "ref": f"$cfg_opt_{n}"}]
    spelled = _spelled(opt_name, opt_args)
    if sched is not None:
        calls.append({"make": sched[0],
                      "values": [{"key": "optimizer", "ref": f"$cfg_opt_{n}"}] + [_value(k, v) for k, v in sched[1].items()],
                      "as": f"$cfg_sched_{n}"})
        configure.append({"key": "scheduler", "ref": f"$cfg_sched_{n}"})
        spelled += " under " + _spelled(sched[0], sched[1])
    calls.append({"method": "configure", "values": configure})
    calls.append({"method": "fit", "tamper": True,
                  "arrays": [{"key": "X", "dtype": "F32", "shape": [6, 3], "data": _flat(X)},
                             {"key": "y", "dtype": "F32", "shape": [6, 2], "data": _flat(Y)}],
                  "values": [_value("epochs", STEPS), _value("batch_size", 6), _value("shuffle", False),
                             _value("seed", 0)]})
    calls.append({"method": "state_dict", "digest": True})
    return {
        "lane": "identity.torch-training." + name, "profile": "identity",
        "note": (f"{spelled}: Linear(3, 4), Tanh, Linear(4, 2) under MSELoss from fixed weights, ten full-batch "
                 f"steps on six fixed samples. Independent answer: torch {torch_version} (float32), pinned by "
                 f"tools/oracle/gen_torch_training.py in tests/native/fixtures/torch_training/{name}.json: the loss "
                 "of every step (loss_curve_) and the final weights. Tamper: X's first word."),
        "expect_source": (f"torch {torch_version} torch.optim.{spelled.split(' under ')[0]}"
                          + (f", torch.optim.lr_scheduler.{_spelled(sched[0], sched[1])}" if sched else "")
                          + f", float32, called once offline ({REGEN}); tolerance: {WHY}"),
        "estimator": "Sequential", "fit": False, "calls": calls,
        "expect": [{"name": key, "values": state[key], "atol": ATOL}
                   for key in ("0.weight", "0.bias", "2.weight", "2.bias")],
        "expect_attributes": [{"of": "loss_curve_", "values": losses, "tolerance": ATOL, "dtype": "F32",
                               "shape": [STEPS]}],
    }


def fixture_of(case, losses, state, torch_version, distance):
    name, opt_name, opt_args, sched = case
    return {
        "source": "tools/oracle/gen_torch_training.py (a pinned reference: regenerate, never edit)",
        "regenerate": REGEN,
        "reference": f"torch {torch_version}, CPU, float32",
        "torch_version": torch_version,
        "torch_settings": SETTINGS,
        "float64_distance": distance,
        "case": name,
        "optimizer": {"class": opt_name, "arguments": opt_args},
        "scheduler": None if sched is None else {"class": sched[0], "arguments": sched[1]},
        "model": "Linear(3, 4), Tanh, Linear(4, 2); MSELoss(reduction='mean'); one full batch a step, no shuffle",
        "steps": STEPS,
        "initial_state": {"0.weight": W0, "0.bias": B0, "2.weight": W2, "2.bias": B2},
        "X": X, "y": Y,
        "loss_per_step": losses,
        "final_state": state,
        "tolerance": {"atol": ATOL, "why": WHY},
    }


def _dump(obj):
    return json.dumps(obj, indent=1, sort_keys=False) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--write", action="store_true", help="rewrite the fixtures and the verify tests")
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1, help="worker processes (default: every core)")
    args = parser.parse_args()
    jobs = max(1, min(args.jobs, len(CASES)))
    # (spawn, never fork: each worker imports torch itself, after its environment is set)
    with ProcessPoolExecutor(max_workers=jobs, mp_context=multiprocessing.get_context("spawn"),
                             initializer=start_worker) as pool:
        results = list(pool.map(run_case, CASES))
    outputs = {}
    lanes = []
    version = results[0][3]
    for index, (case, result) in enumerate(zip(CASES, results)):
        name, losses, state, torch_version, distance = result
        if name != case[0]:
            raise SystemExit(f"gen_torch_training: case order lost ({name} for {case[0]})")
        if not distance < ATOL / 4:
            raise SystemExit(f"gen_torch_training: {name}: float32 and float64 differ by {distance}, too near the "
                             f"tolerance {ATOL}: nothing written")
        outputs[FIXTURES / (name + ".json")] = _dump(fixture_of(case, losses, state, torch_version, distance))
        lanes.append(lane_of(index, case, losses, state, torch_version))
    outputs[LANES] = _dump({
        "source": ("GENERATED by tools/oracle/gen_torch_training.py; do not edit (lane w995, 2026-12-28; "
                   "docs/plans/OPEN_WORK_0.9.2.md B 3 V1): training behaviour against pinned PyTorch fixtures, one "
                   f"verify test per optimizer and schedule, torch {version} called once offline. The records are "
                   "tests/native/fixtures/torch_training/*.json. Fault arms: every arm of the optimizers' bodies "
                   "moves these tests; w995-beta-power-unsquared (sequence/opt_torch_body.mojo torch_beta_power) "
                   "moves the Adam, AdamW, Adamax and NAdam ones from step two."),
        "lanes": lanes,
    })
    stale = []
    for path, text in outputs.items():
        current = path.read_text() if path.exists() else None
        if current != text:
            stale.append(path)
            if args.write:
                path.parent.mkdir(parents=True, exist_ok=True)
                part = path.with_name(path.name + f".{os.getpid()}.part")
                part.write_text(text)
                os.replace(part, path)  # (whole or not at all)
    word = "wrote" if args.write else "differs"
    for path in stale:
        print(f"gen_torch_training: {word} {path.relative_to(REPO)}")
    print(f"gen_torch_training: {len(CASES)} cases, {jobs} worker(s), torch {version}, "
          f"{len(stale)} of {len(outputs)} files {'written' if args.write else 'differ'}")
    return 0 if (args.write or not stale) else 1


if __name__ == "__main__":
    sys.exit(main())
