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
And (lane w662) torch's own get_last_lr() sequences of the schedule member cases of
src/capi/tests/member_cases_w662.json (`schedule_case_values`), compared with the cases' hand work. And (lane w667)
torch's parameters and state after the parameter-group member cases of src/capi/tests/member_cases_w667.json
(`group_case_values`: SGD's two rates, AdamW's no-decay group, add_param_group over SGD and RMSprop, a group's lr set
as param_groups[1]['lr'] = x), compared with the cases' hand work.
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


#: lane w661 (task O): the member cases of src/capi/tests/member_cases_w661.json (compared only: a member case's hand
#: work is fixed by hand, never rewritten). Each: the torch optimizer, the parameter, the step gradients, the buffers.
#: LAMB has no torch class (timm's Lamb; its case is hand-worked only).
MEMBER_CASES = ROOT / "src" / "capi" / "tests" / "member_cases_w661.json"


def _steps(make, p0, grads, names):
    """`make(params)` over one float32 tensor p0; one step per gradient; the state's `names` as float32 lists."""
    import torch
    p = torch.nn.Parameter(torch.tensor(p0, dtype=torch.float32))
    opt = make([p])
    for g in grads:
        p.grad = torch.tensor(g, dtype=torch.float32)
        opt.step()
    state = opt.state[p]
    return {name: [float(x) for x in state[name].to(torch.float32).tolist()] for name in names}


def member_case_values():
    """{case: {state name: values}} from torch."""
    import torch
    o = torch.optim
    return {
        "w661_adam_two_steps": _steps(lambda ps: o.Adam(ps, lr=0.5, betas=(0.5, 0.75), eps=2.0, foreach=False),
                                      [1.0, -2.0], [[2.0, -6.0], [2.0, -6.0]], ["exp_avg", "exp_avg_sq"]),
        "w661_rmsprop_maximize_momentum": _steps(
            lambda ps: o.RMSprop(ps, lr=0.5, alpha=0.75, momentum=0.5, maximize=True, foreach=False),
            [1.0, -2.0], [[2.0, -6.0]], ["square_avg", "momentum_buffer"]),
        "w661_adagrad_maximize_weight_decay": _steps(
            lambda ps: o.Adagrad(ps, lr=0.5, weight_decay=0.5, maximize=True, foreach=False),
            [2.0, -4.0], [[2.0, -6.0]], ["sum"]),
        "w661_adamax_maximize_two_steps": _steps(
            lambda ps: o.Adamax(ps, lr=0.5, betas=(0.5, 0.75), maximize=True, foreach=False),
            [1.0, -2.0], [[2.0, -6.0], [4.0, -2.0]], ["exp_avg", "exp_inf"]),
        "w661_nadam_maximize_two_steps": _steps(
            lambda ps: o.NAdam(ps, lr=0.5, betas=(0.5, 0.75), momentum_decay=0.0, maximize=True, foreach=False),
            [1.0, -2.0], [[2.0, -6.0], [4.0, -2.0]], ["exp_avg", "exp_avg_sq"]),
    }


def member_case_problems():
    """Every w661 member case expectation that differs from torch's value."""
    doc = json.loads(MEMBER_CASES.read_text())
    want = member_case_values()
    problems = []
    for case in doc["cases"]:
        got = want.get(case["name"])
        if got is None:
            continue
        for call in case["calls"]:
            for e in call.get("expect", []):
                key = e["of"].rsplit(".", 1)[-1]
                if e["values"] != got.get(key):
                    problems.append("%s %s: case %s, torch %s" % (case["name"], e["of"], e["values"], got.get(key)))
    return problems


#: lane w662 (task O): the schedules in PyTorch's form, src/capi/tests/member_cases_w662.json (compared only, as w661's):
#: torch's own get_last_lr() after construction and after each step, each case's sequence of `lrs` expectations in
#: the case's order, and (OneCycleLR with cycle_momentum) the group's momentum after construction and each step
SCHEDULE_CASES = ROOT / "src" / "capi" / "tests" / "member_cases_w662.json"


def _sgd(lr, momentum=0.0):
    import torch
    return torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=lr, momentum=momentum)


def _lrs(sched, opt, steps, metrics=None, epochs=None):
    """get_last_lr()[0] after construction and after each of `steps` steps (opt.step() first, as torch asks);
    `metrics` a ReduceLROnPlateau's per-step metric, `epochs` a deprecated step(epoch) per step (None: step())."""
    out = [] if metrics is not None else [float(sched.get_last_lr()[0])]
    for k in range(steps):
        opt.step()
        if metrics is not None:
            sched.step(metrics[k])
        elif epochs is not None and epochs[k] is not None:
            sched.step(epochs[k])
        else:
            sched.step()
        out.append(float(sched.get_last_lr()[0]))
    return out


def schedule_case_values():
    """{case: {"lrs": [rates in order], "momentum": [...]}} from torch."""
    import warnings
    import torch
    s = torch.optim.lr_scheduler
    warnings.simplefilter("ignore")  # the deprecated step(epoch) and the step-order warnings
    out = {}
    o = _sgd(1.0)
    out["w662_step_lr_five_steps"] = {"lrs": _lrs(s.StepLR(o, step_size=2, gamma=0.5), o, 5)}
    o = _sgd(0.1)
    sc = s.OneCycleLR(o, max_lr=1.0, total_steps=10, pct_start=0.25, anneal_strategy="linear", div_factor=4.0,
                      final_div_factor=2.0, three_phase=True, cycle_momentum=False)
    out["w662_one_cycle_three_phase_boundaries"] = {"lrs": _lrs(sc, o, 4, epochs=[None, None, None, 9])}
    o = _sgd(1.0)
    pl = s.ReduceLROnPlateau(o, factor=0.5, patience=2, threshold=0.0)
    seq = _lrs(pl, o, 4, metrics=[1.0, 1.0, 1.0, 1.0])
    out["w662_reduce_lr_on_plateau_after_patience"] = {"lrs": [seq[2], seq[3]]}
    o = _sgd(1.0)
    pl = s.ReduceLROnPlateau(o, mode="max", threshold_mode="abs", threshold=0.5, patience=0, factor=0.25)
    out["w662_reduce_lr_on_plateau_max_abs"] = {"lrs": _lrs(pl, o, 2, metrics=[1.0, 1.25])}
    o = _sgd(1.0)
    c = s.ConstantLR(o, factor=0.5, total_iters=10)
    e = s.ExponentialLR(o, gamma=0.5)
    out["w662_sequential_lr_switches_at_its_milestone"] = {"lrs": _lrs(s.SequentialLR(o, [c, e], milestones=[2]), o,
                                                                       4)}
    o = _sgd(1.0)
    c = s.ConstantLR(o, factor=0.5, total_iters=2)
    e = s.ExponentialLR(o, gamma=0.5)
    out["w662_chained_scheduler_multiplies_its_factors"] = {"lrs": _lrs(s.ChainedScheduler([c, e]), o, 3)}
    o = _sgd(0.1, momentum=0.9)
    oc = s.OneCycleLR(o, max_lr=1.0, total_steps=10, pct_start=0.3, anneal_strategy="linear", div_factor=4.0,
                      base_momentum=0.5, max_momentum=1.0)
    lrs, mom = [float(o.param_groups[0]["lr"])], [float(o.param_groups[0]["momentum"])]
    for _ in range(2):
        o.step()
        oc.step()
        lrs.append(float(o.param_groups[0]["lr"]))
        mom.append(float(o.param_groups[0]["momentum"]))
    out["w662_one_cycle_cycles_sgd_momentum"] = {"0.lr": lrs, "0.momentum": mom}
    o = _sgd(1.0)
    st = s.StepLR(o, step_size=1, gamma=0.5)
    first = _lrs(st, o, 2)[-1]
    o2 = _sgd(1.0)
    t = s.StepLR(o2, step_size=1, gamma=0.5)
    t.load_state_dict(st.state_dict())
    loaded = float(t.get_last_lr()[0])
    o2.step()
    t.step()
    out["w662_state_dict_round_trip"] = {"_last_lr": [float(first)], "lrs": [loaded, float(t.get_last_lr()[0])]}
    # audit lane w676: RMSprop's momentum cycled by CyclicLR ("momentum" in its defaults), and StepLR's recursion over
    # a rate set between steps (torch's param_groups[0]["lr"] = 0.25)
    o = torch.optim.RMSprop([torch.nn.Parameter(torch.zeros(1))], lr=0.1, momentum=0.9)
    cy = s.CyclicLR(o, base_lr=0.25, max_lr=1.0, step_size_up=2, base_momentum=0.5, max_momentum=1.0)
    lrs, mom = [float(o.param_groups[0]["lr"])], [float(o.param_groups[0]["momentum"])]
    for _ in range(2):
        o.step()
        cy.step()
        lrs.append(float(o.param_groups[0]["lr"]))
        mom.append(float(o.param_groups[0]["momentum"]))
    out["w676_cyclic_cycles_rmsprop_momentum"] = {"0.lr": lrs, "0.momentum": mom}
    o = _sgd(1.0)
    st = s.StepLR(o, step_size=2, gamma=0.5)
    o.param_groups[0]["lr"] = 0.25
    seq = []
    for _ in range(2):
        o.step()
        st.step()
        seq.append(float(st.get_last_lr()[0]))
    out["w676_step_lr_carries_a_rate_set_between_steps"] = {"lrs": seq}
    return out


def schedule_case_problems():
    """Every w662 member case expectation that differs from torch's value (each named output's expectations, in the
    case's order, against torch's sequence)."""
    doc = json.loads(SCHEDULE_CASES.read_text())
    want = schedule_case_values()
    problems = []
    for case in doc["cases"]:
        got = want.get(case["name"])
        if got is None:
            continue
        seen = {}
        for call in case["calls"]:
            for e in call.get("expect", []):
                key = e.get("of")
                if key not in got:
                    continue
                k = seen.get(key, 0)
                seen[key] = k + 1
                if k >= len(got[key]) or e["values"] != [got[key][k]]:
                    problems.append("%s %s #%d: case %s, torch %s" % (case["name"], key, k, e["values"],
                                                                     got[key][k] if k < len(got[key]) else None))
    return problems


GROUP_CASES = ROOT / "src" / "capi" / "tests" / "member_cases_w667.json"


def group_case_values():
    """{case: {expect name: values}} from torch for the parameter-group member cases of member_cases_w667.json (lane
    w667): the same models (a layer_norm's weight [1, 1, 1] and bias [0, 0, 0], or two layers), the same groups and
    gradients, the parameters after the steps (the cases' state_dict "<layer>.weight" / "<layer>.bias") and the
    optimizer state's buffers ("state.<i>.<buffer>", "state.<i>.step"), each as float32."""
    import torch

    o = torch.optim

    def f32(t):
        return [float(x) for x in t.detach().to(torch.float32).reshape(-1).tolist()]

    def layer():
        return (torch.nn.Parameter(torch.ones(3)), torch.nn.Parameter(torch.zeros(3)))

    g_w = torch.tensor([0.25, 0.5, -0.5])
    g_b = torch.tensor([1.0, -0.25, 0.125])
    out = {}
    w, b = layer()
    opt = o.SGD([{"params": [w]}, {"params": [b], "lr": 0.25}], lr=0.5, foreach=False)
    w.grad, b.grad = g_w.clone(), g_b.clone()
    opt.step()
    out["w667_sgd_two_groups_two_rates"] = {"0.weight": f32(w), "0.bias": f32(b)}
    w0, b0 = layer()
    w1, b1 = layer()
    opt = o.AdamW([{"params": [w0, b0]}, {"params": [w1, b1], "weight_decay": 0.0}], lr=0.5, betas=(0.5, 0.75),
                  eps=0.0, weight_decay=0.5, foreach=False)
    for p, g in ((w0, g_w), (b0, g_b), (w1, g_w), (b1, g_b)):
        p.grad = g.clone()
    opt.step()
    out["w667_adamw_no_decay_group"] = {"0.weight": f32(w0), "0.bias": f32(b0), "1.weight": f32(w1), "1.bias": f32(b1)}
    # (Lion is not torch's; its first step is sign(g) at each group's rate, worked in the case)
    a = torch.nn.Parameter(torch.tensor([1.0, 2.0, -1.0]))
    opt = o.SGD([a], lr=0.5, momentum=0.5, foreach=False)
    a.grad = g_w.clone()
    opt.step()
    c = torch.nn.Parameter(torch.zeros(3))
    opt.add_param_group({"params": [c], "lr": 0.25})
    a.grad, c.grad = g_w.clone(), g_b.clone()
    opt.step()
    out["w667_add_param_group_keeps_old_state"] = {
        "state.0.momentum_buffer": f32(opt.state[a]["momentum_buffer"]),
        "state.1.momentum_buffer": f32(opt.state[c]["momentum_buffer"])}
    a = torch.nn.Parameter(torch.tensor([1.0, 2.0, -1.0]))
    opt = o.RMSprop([a], lr=0.25, alpha=0.5, foreach=False)
    a.grad = g_w.clone()
    opt.step()
    c = torch.nn.Parameter(torch.zeros(3))
    opt.add_param_group({"params": [c], "lr": 0.5})
    a.grad, c.grad = g_w.clone(), g_b.clone()
    opt.step()
    out["w667_add_param_group_sequence_optimizer"] = {
        "state.0.square_avg": f32(opt.state[a]["square_avg"]), "state.0.step": [float(opt.state[a]["step"])],
        "state.1.square_avg": f32(opt.state[c]["square_avg"]), "state.1.step": [float(opt.state[c]["step"])]}
    w, b = layer()
    opt = o.SGD([{"params": [w]}, {"params": [b], "lr": 0.25}], lr=0.5, foreach=False)
    opt.param_groups[1]["lr"] = 0.125
    w.grad, b.grad = g_w.clone(), g_b.clone()
    opt.step()
    out["w667_set_group_option_lr"] = {"0.weight": f32(w), "0.bias": f32(b)}
    return out


def group_case_problems():
    """Every w667 member case expectation (of the names torch computes) that differs from torch's value; the LAST
    expectation of each name in a case is the one after every step."""
    doc = json.loads(GROUP_CASES.read_text())
    want = group_case_values()
    problems = []
    for case in doc["cases"]:
        got = want.get(case["name"])
        if got is None:
            continue
        last = {}
        for call in case["calls"]:
            for e in call.get("expect", []):
                if e.get("of") in got and "values" in e:
                    last[e["of"]] = e["values"]
        for key, values in sorted(last.items()):
            if values != got[key]:
                problems.append("%s %s: case %s, torch %s" % (case["name"], key, values, got[key]))
    return problems


def main(argv):
    write = "--write" in argv
    doc = json.loads(LANES.read_text())
    want = torch_values()
    member = member_case_problems() + schedule_case_problems() + group_case_problems()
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
    for line in problems + member:
        print(line)
    return 1 if member or (problems and not write) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
