#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""PyTorch's own values of task O's hand-worked verify tests (lane w655, 2026-12-23; docs/plans/
PYTORCH_ALIGNMENT_2026-12-21.md task O): the expectations of core/schema/verify_lanes.d/nn_optim_task_o.json, worked
by hand there, computed here with torch so the hand work is checked against the reference.

    python3 -I tools/oracle/gen_task_o.py [--write]

Without --write it compares torch's values with every lane's "expect" and exits 1 naming each difference; with
--write it rewrites the "expect" values from torch (the notes keep the hand work). Run it offline, ONCE per change,
with an environment holding torch (2.11 was read for task O); nothing here is imported by a test, a verify run or the
product, and torch never runs in a test (AGENTS.md "Correctness nets").

The lanes:
- identity.optim-maximize.rmsprop-centered: torch.optim.RMSprop(lr=0.5, alpha=0.5, centered=True, maximize=True,
  foreach=False), one step on p = [1, -2] with g = [2, -6]; state[p]['grad_avg'] and ['square_avg'].
- identity.optim-decoupled.adam: torch.optim.Adam(lr=0.5, betas=(0.5, 0.75), eps=2.0, weight_decay=0.5,
  decoupled_weight_decay=True, foreach=False), the same step; state[p]['exp_avg'] and ['exp_avg_sq'].
- identity.native-schedule-series.onecycle_three_phase_hand: torch.optim.lr_scheduler.OneCycleLR(max_lr=1.0,
  total_steps=10, pct_start=0.25, anneal_strategy='linear', div_factor=4.0, final_div_factor=2.0, three_phase=True,
  cycle_momentum=False) on a dummy SGD: the rates of steps 0 .. 3 (Mojolearn's lr_at(1) .. lr_at(4)), as float32.
"""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
LANES = ROOT / "src" / "core" / "schema" / "verify_lanes.d" / "nn_optim_task_o.json"


def _one_step(make, names):
    """`make(params)` an optimizer over one float32 tensor p = [1, -2]; one step with g = [2, -6]; the state's
    `names` as float32 lists."""
    import torch
    p = torch.nn.Parameter(torch.tensor([1.0, -2.0], dtype=torch.float32))
    opt = make([p])
    p.grad = torch.tensor([2.0, -6.0], dtype=torch.float32)
    opt.step()
    state = opt.state[p]
    return {name: [float(x) for x in state[name].to(torch.float32).tolist()] for name in names}


def torch_values():
    """{lane: {expect name: values}} from torch."""
    import torch
    out = {}
    out["identity.optim-maximize.rmsprop-centered"] = _one_step(
        lambda ps: torch.optim.RMSprop(ps, lr=0.5, alpha=0.5, centered=True, maximize=True, foreach=False),
        ["grad_avg", "square_avg"])
    out["identity.optim-decoupled.adam"] = _one_step(
        lambda ps: torch.optim.Adam(ps, lr=0.5, betas=(0.5, 0.75), eps=2.0, weight_decay=0.5,
                                    decoupled_weight_decay=True, foreach=False),
        ["exp_avg", "exp_avg_sq"])
    dummy = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    sched = torch.optim.lr_scheduler.OneCycleLR(dummy, max_lr=1.0, total_steps=10, pct_start=0.25,
                                                anneal_strategy="linear", div_factor=4.0, final_div_factor=2.0,
                                                three_phase=True, cycle_momentum=False)
    rates = []
    for _ in range(4):
        rates.append(float(torch.tensor(sched.get_last_lr()[0], dtype=torch.float32)))
        dummy.step()
        sched.step()
    out["identity.native-schedule-series.onecycle_three_phase_hand"] = {"values": rates}
    return out


def main(argv):
    write = "--write" in argv
    doc = json.loads(LANES.read_text())
    want = torch_values()
    problems = []
    for lane in doc["lanes"]:
        got = want.get(lane["lane"], {})
        for e in lane.get("expect", []):
            key = e["name"].rsplit(".", 1)[-1]
            if key not in got:
                problems.append("%s: torch gives no %s" % (lane["lane"], e["name"]))
            elif e["values"] != got[key]:
                problems.append("%s %s: lane %s, torch %s" % (lane["lane"], e["name"], e["values"], got[key]))
                if write:
                    e["values"] = got[key]
    if write and problems:
        LANES.write_text(json.dumps(doc, indent=1) + "\n")
    for line in problems:
        print(line)
    return 1 if problems and not write else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
