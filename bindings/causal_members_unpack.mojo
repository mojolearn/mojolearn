# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""UNPACK of the causal family's nuisance MEMBERS (lane cov-nf-c-gpu-causal, 2026-12-01, the GPU-gap round): a
LogisticRegression, LinearRegression or Ridge admitted as the linear family's native member (core/member_abi.mojo;
the worked caller this follows: bindings/prep_rank_logreg_door.mojo).

HOW. python/mojolearn/_causal_door.py enters, once per process (the estimator hub's pass), three unfitted templates
(`causal_logit_template` LogisticRegression(), `causal_linear_template` LinearRegression(), `causal_ridge_template`
Ridge()) and the hub's plan table (`causal_msel_estimators`) into the family's context. Per member, this module reads
the template's class plan, copies the template's instance fields, writes the causal call's parameters into the copy
(C, penalty, tol, max_iter, fit_intercept, class_weight; alpha; fit_intercept; and the causal call's `device` word,
so the member's route is the call's column), and admits it with the linear family's OWN admission
(providers/python/member_logistic_boundary_door.mojo `logistic_member_admit`, member_linear_boundary_door.mojo
`linear_member_admit`: its parameter checks, its route), then resolves the entry (`member_resolve_family`). The
template object is never fitted or mutated by a fit (a member fit writes only its own state).

Python objects live only here; RUN gets the typed `MemberPlan` (in the spec) and the door keeps `pins` (the images'
owners) alive past the last member call. No module state.
"""
from std.python import Python, PythonObject
from bindings.py_balanced import py_call, py_type, py_get, py_setitem
from bindings.py_attr import py_attr
from bindings.member_owner_unpack import MemberOwner
from bindings.member_logistic_boundary_door import logistic_member_admit
from bindings.member_linear_boundary_door import linear_member_admit
from core.member_abi import member_resolve_family
from core.member_abi import (
    member_kind_capabilities, MEMBER_CAN_FIT, MEMBER_CAN_EXPORT, MEMBER_GIL_FREE, MEMBER_GIL_DOOR,
)
from core.member_families import MEMBER_FAMILY_LOGISTIC, MEMBER_FAMILY_LINEAR
from core.device_route import DEVICE_CPU
from core.member_abi import MemberPlan
from core.device_work_lock import device_work_at
from causal.nuisance import LogitSpec, LinearSpec, REG_RIDGE


struct CausalHold(Movable):
    """What keeps the admitted members' images loaded until the door's RUN returned (a list of pin tuples)."""
    var pins: PythonObject

    def __init__(out self) raises:
        self.pins = Python.list()

    def keep(mut self, pins: PythonObject) raises:
        _ = py_call(py_attr(self.pins, "append"), pins)


def _template(key: String, who: String, context: PythonObject) raises -> PythonObject:
    var t = py_get(context, PythonObject(key), PythonObject(None))
    if t is None:
        raise Error("ImportError: " + who + ": the causal family's member templates are not connected (the linear "
                    + "model family's native members must be loaded; python/mojolearn/_causal_door.py)")
    return t


def _admit(template: PythonObject, overrides: PythonObject, family: Int, kind: Int, who: String,
           context: PythonObject, b: PythonObject, mut hold: CausalHold) raises -> MemberOwner:
    var registry = py_get(context, PythonObject("causal_msel_estimators"), PythonObject(None))
    if registry is None:
        raise Error("ImportError: " + who + ": the native estimator plans are not connected")
    var plan = py_get(registry, py_type(template), PythonObject(None))
    if plan is None or py_get(plan, PythonObject("member"), PythonObject(None)) is None:
        raise Error("ImportError: " + who + ": " + String(py_attr(py_type(template), "__name__"))
                    + " has no connected native member in this installation")
    var member_context = plan["context"]
    var own = py_call(plan["fields_get"], template, py_type(template))
    var fields = py_call(b.dict, own)
    var keys = py_call(b.list, overrides)
    for i in range(Int(py=py_call(b.len, keys))):  # small-loop(the few parameter words of the call)
        py_setitem(fields, keys[i], py_get(overrides, keys[i]))
    # the leaf family's own admission (bindings/member_leaf_boundary_door.mojo `member_leaf_fill` reaches the same
    # two), then the entry of the route it filled: only the linear family's admits are compiled in, not every
    # family's member boundary
    var owner = MemberOwner()
    owner.plan.family = family
    owner.plan.kind = kind
    var filled = False
    if family == MEMBER_FAMILY_LOGISTIC:
        filled = logistic_member_admit(template, fields, kind, member_context, b, owner)
    else:
        filled = linear_member_admit(template, fields, kind, member_context, b, owner)
    if not filled:
        raise Error("ImportError: " + who + ": " + String(py_attr(py_type(template), "__name__"))
                    + " has no connected native member in this installation")
    owner.plan.member = member_resolve_family(family, owner.plan.route)
    owner.published = True
    var mask = member_kind_capabilities(owner.plan)
    if (mask & (MEMBER_CAN_FIT | MEMBER_CAN_EXPORT)) != (MEMBER_CAN_FIT | MEMBER_CAN_EXPORT):
        raise Error("ImportError: " + who + ": the " + String(py_attr(py_type(template), "__name__"))
                    + " member cannot fit and export its coefficients")
    owner.plan.classes = 2 if family == MEMBER_FAMILY_LOGISTIC else 0
    hold.keep(owner.pins)
    hold.keep(Python.tuple(fields, own))
    return owner^


def logit_member(mut spec: LogitSpec, model: PythonObject, device: PythonObject, who: String,
                 context: PythonObject, b: PythonObject, mut hold: CausalHold) raises:
    """Admit the propensity model `spec` describes (the door's `logit_spec` read and checked it from `model`) as a
    LogisticRegression member on the causal call's `device`."""
    var o = Python.dict()
    var c = 1.0
    var penalty = PythonObject("l2")
    if model is not None and not (py_type(model) is b.str):
        c = Float64(py=py_call(b.float, py_attr(model, "C")))
        penalty = py_attr(model, "penalty")
    py_setitem(o, PythonObject("C"), PythonObject(c))
    py_setitem(o, PythonObject("penalty"), penalty)
    py_setitem(o, PythonObject("tol"), PythonObject(spec.tol))
    py_setitem(o, PythonObject("max_iter"), PythonObject(spec.max_iter))
    py_setitem(o, PythonObject("fit_intercept"), PythonObject(spec.intercept))
    py_setitem(o, PythonObject("class_weight"), PythonObject(None))
    py_setitem(o, PythonObject("device"), device)
    var owner = _admit(_template("causal_logit_template", who, context), o, MEMBER_FAMILY_LOGISTIC, 0, who, context,
                       b, hold)
    var mask = member_kind_capabilities(owner.plan)
    spec.parallel = _on_workers(mask, owner)
    spec.release = (mask & (MEMBER_GIL_FREE | MEMBER_GIL_DOOR)) != 0
    spec.plan = owner.plan.copy()


def _on_workers(mask: Int, owner: MemberOwner) -> Bool:
    """Whether the causal RUN may fit this member on host workers: its kind is MEMBER_GIL_FREE AND its route is
    the CPU. THE GIL RULE's worker mode is traced for the host route only: on a GPU route every member call of the
    kind enqueues on the image's ONE process DeviceContext (core/neural_context.mojo `process_ctx`), and the linear
    kinds' own trace says "on a GPU route the callers run one worker" (glm/linear_member.mojo, MEMBER_OP_CAPABILITIES),
    as the member-set RUN does (core/member_set_run.mojo `member_set_run_workers`: one worker when a member runs on
    a GPU). Lane TFIX4, 2026-12-06: DRLearner.fit and the S/T/X-learners' fit on the Apple GPU ran their 3 k (or 2 + 1)
    member fits on host_parallelize workers at once on one Metal context and segfaulted (process_ctx inside
    _mojolearn_native_linear_m1 on a worker; a Metal command-buffer completion releasing freed private data;
    test_causal_dr, test_causal_uplift exit 139, build 77389f4a07); cause from ffb782d77c (cov-nf-c-gpu-causal), which
    read the kind's bit alone. Read once per member at UNPACK; the fits on a GPU route run one after another on the
    calling thread (the same work, the same bits: the units are independent)."""
    return (mask & MEMBER_GIL_FREE) != 0 and owner.plan.route.device == DEVICE_CPU


def member_on_gpu(plan: MemberPlan) -> Bool:
    """The member is admitted (family set) and its route is a GPU image, not the CPU. A spec the call does not use
    (the X-learner's propensity model in an S- or T-learner) keeps `MemberPlan()`, whose route word is the GPU's 0."""
    return plan.family >= 0 and plan.route.device != DEVICE_CPU


def causal_work_at(gpu: Bool) raises -> Int:
    """The process's device-work word for a door that releases the GIL around member fits on a GPU route
    (core/device_work_lock.mojo THE RULE; lane TFIX4, 2026-12-06: the msel door holds it since f1cb613b11, the causal
    doors did not, so a causal fit and another Python thread's GPU work enqueued on one process context at once);
    0 for host routes, which take nothing. Read once per public call with the GIL held. Lane device-lock: the
    per-device re-entrant table of core/device_work_lock.mojo; a door-level hold (these doors drive the member fits
    themselves; they move to core with the Python pass)."""
    return device_work_at(1) if gpu else 0


def linear_member(mut spec: LinearSpec, device: PythonObject, who: String, context: PythonObject, b: PythonObject,
                  mut hold: CausalHold) raises:
    """Admit the outcome model `spec` describes as a LinearRegression or Ridge member on the call's `device`."""
    var o = Python.dict()
    py_setitem(o, PythonObject("fit_intercept"), PythonObject(spec.intercept))
    py_setitem(o, PythonObject("device"), device)
    var key = "causal_linear_template"
    if spec.kind == REG_RIDGE:
        key = "causal_ridge_template"
        py_setitem(o, PythonObject("alpha"), PythonObject(spec.alpha))
    var owner = _admit(_template(key, who, context), o, MEMBER_FAMILY_LINEAR, 1 if spec.kind == REG_RIDGE else 0, who,
                       context, b, hold)
    var mask = member_kind_capabilities(owner.plan)
    spec.parallel = _on_workers(mask, owner)
    spec.release = (mask & (MEMBER_GIL_FREE | MEMBER_GIL_DOOR)) != 0
    spec.plan = owner.plan.copy()
