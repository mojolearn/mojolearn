#!/usr/bin/env python3
"""ONE-TIME REWRITE: Sequential.configure's old string form into the object form (lane w650, 2026-12-23;
docs/plans/PYTORCH_ALIGNMENT_2026-12-21.md task S6).

`configure(loss='mse', optimizer='adam', lr=0.01, schedule='step', step_size=2, ...)` was removed: configure takes a
loss object of mojolearn.nn, an optimizer object of mojolearn.optim made without parameters, and a schedule object
(autograd/sequential_compile_admit.mojo `seq_configure_options`). This script rewrites every configure call of the
verify tests (core/schema/verify_lanes.json, core/schema/verify_lanes.d/*.json) and of the member cases
(capi/tests/member_cases*.json) into the calls that make the objects with the EQUIVALENT arguments, then configure
with references to them, in the case grammar the readers take today:

  verify tests (tools/ops/gen_verify_table.py `calls_lines`):
    {"make": "SGD", "values": [{"key": "lr", "kind": "float", "number": 0.1}], "as": "$cfg_opt_1"}
    {"method": "configure", "values": [{"key": "loss", "ref": "$cfg_loss_1"}, {"key": "optimizer", "ref": ...}]}
  member cases (tools/ops/conformance_cases.py `make`, `_construct`, `_values`):
    {"make": {"estimator": "SGD", "construct": [{"param": "lr", "kind": "float", "value": 0.1}]}, "as": "$cfg_opt_1"}
    {"method": "configure", "values": [{"key": "loss", "ref": "$cfg_loss_1"}, ...]}
  a schedule is made over the optimizer made beside it (audit w673; lane w662: torch's schedules take it first):
    verify tests {"make": "StepLR", "values": [{"key": "optimizer", "ref": "$cfg_opt_1"}, ...], "as": "$cfg_sched_1"}
    member cases {"make": {"estimator": "StepLR", "construct": [{"param": "optimizer", "ref": "$cfg_opt_1"}, ...]}, ...}

EQUIVALENT means the same compile words, hence the same bits: each old option is written only where it changes the
object from its class default, and every class default that differs from the old configure default is written
(AdamW's weight_decay 0.0, the optimizers' lr). A call whose old options cannot be said by the objects (an option of
another loss, optimizer or schedule with a value other than its default; reduction='batchmean' with a loss other than
KLDivLoss; one_cycle or cyclic with cycle_momentum=True, which the old form refused; a call that expects a refusal,
whose refusal may now be met at an object's construction; a value read from an earlier call) FAILS, naming the file
and the call; nothing is written while any call fails. The text of each file is kept: only the configure call's own
text is replaced (the object calls are put before it, on its line or, when it began a line, one per line at its
indent; a call written in json.dump's indented form is rewritten in that form, at its indent unit).

Usage (the orchestrator, once, at the merge; laptop, no library, no network):
    python3 tools/ops/once/configure_objects_rewrite.py --dry-run   # per file found / rewritten / failed, failures
    python3 tools/ops/once/configure_objects_rewrite.py --check     # counts per file; changes nothing; exit 1 if any
    python3 tools/ops/once/configure_objects_rewrite.py             # rewrites in place; prints counts per file
Idempotent: a configure call already in the object form (its loss a reference) is left as it is.

Serial by nature: a text rewrite of about 25 files once (well under a second); nothing to split across cores.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "src"

CALL_START = re.compile(r'\{\s*"method"\s*:\s*"configure"')
NAME_RE = re.compile(r'"\$cfg_[a-z]+_(\d+)"')


class RewriteError(Exception):
    pass


# ---- the old configure signature's defaults (core/schema/nn_sequential.json before lane w650)
OLD_DEFAULTS = {
    "loss": "mse", "optimizer": "adam", "lr": 0.001, "momentum": None, "nesterov": False, "beta1": 0.9,
    "beta2": 0.999, "eps": None, "weight_decay": None, "schedule": "constant", "step_size": 1, "gamma": None,
    "huber_delta": 1.0, "tol": 0.0001, "n_iter_no_change": 0, "reduction": "mean", "pos_weight": 1.0, "beta": 1.0,
    "blank": 0, "zero_infinity": False, "alpha": 0.99, "centered": False, "lr_decay": 0.0,
    "initial_accumulator_value": 0.0, "max_grad_norm": "auto", "trust_clip": False, "always_adapt": False,
    "milestones": None, "T_max": None, "eta_min": 0.0, "T_0": None, "T_mult": 1, "warmup_steps": 0,
    "total_steps": None, "pct_start": 0.3, "anneal_strategy": "cos", "div_factor": 25.0, "final_div_factor": 10000.0,
    "three_phase": False, "factor": None, "patience": 10, "threshold": 0.0001, "cooldown": 0, "min_lr": 0.0,
    "cycle_momentum": True, "param_groups": None, "no_decay": None, "start_factor": 1.0 / 3.0, "end_factor": 1.0,
    "total_iters": 5, "power": 1.0, "base_lr": None, "max_lr": None, "step_size_up": 2000, "step_size_down": None,
    "mode": "triangular", "scale_fn": None, "scale_mode": "cycle", "momentum_decay": 0.004,
    "decoupled_weight_decay": False, "rho": 0.9, "clip_grad_value": None, "accumulation_steps": 1,
    "log_input": True, "full": False, "margin": 1.0, "ignore_index": -100, "p": 1, "autocast": None,
    "grad_scaler": False, "init_scale": 65536.0, "growth_factor": 2.0, "backoff_factor": 0.5,
    "growth_interval": 2000, "weight": None,
}
#: configure's own keywords after the rewrite (passed through as given)
PASS_THROUGH = ("clip_grad_value", "accumulation_steps", "tol", "n_iter_no_change", "param_groups", "no_decay",
                "autocast")

#: loss name -> (class, {old option: class parameter}); the options a loss reads
LOSSES = {
    "mse": ("MSELoss", {}), "l1": ("L1Loss", {}), "bce": ("BCELoss", {}), "soft_margin": ("SoftMarginLoss", {}),
    "multilabel_soft_margin": ("MultiLabelSoftMarginLoss", {}), "dice": ("DiceLoss", {}),
    "dice_ce": ("DiceCELoss", {}), "kl_div": ("KLDivLoss", {}),
    "cross_entropy": ("CrossEntropyLoss", {"ignore_index": "ignore_index", "weight": "weight"}),
    "nll": ("NLLLoss", {"ignore_index": "ignore_index", "weight": "weight"}),
    "token_cross_entropy": ("TokenCrossEntropyLoss", {"ignore_index": "ignore_index"}),
    "bce_with_logits": ("BCEWithLogitsLoss", {"pos_weight": "pos_weight"}),
    "huber": ("HuberLoss", {"huber_delta": "delta"}),
    "smooth_l1": ("SmoothL1Loss", {"beta": "beta"}),
    "ctc": ("CTCLoss", {"blank": "blank", "zero_infinity": "zero_infinity"}),
    "poisson_nll": ("PoissonNLLLoss", {"log_input": "log_input", "full": "full"}),
    "hinge_embedding": ("HingeEmbeddingLoss", {"margin": "margin"}),
    "multi_margin": ("MultiMarginLoss", {"p": "p", "margin": "margin"}),
}
LOSS_OPTIONS = {"reduction", "huber_delta", "pos_weight", "beta", "blank", "zero_infinity", "log_input", "full",
                "margin", "ignore_index", "p", "weight"}

#: optimizer name -> (class, {old option: class parameter}); "betas" collects beta1 / beta2
OPTIMIZERS = {
    "sgd": ("SGD", {"weight_decay": "weight_decay"}),
    "momentum": ("SGD", {"momentum": "momentum", "nesterov": "nesterov", "weight_decay": "weight_decay"}),
    "adam": ("Adam", {"beta1": "betas", "beta2": "betas", "eps": "eps", "weight_decay": "weight_decay"}),
    "adamw": ("AdamW", {"beta1": "betas", "beta2": "betas", "eps": "eps", "weight_decay": "weight_decay"}),
    "rmsprop": ("RMSprop", {"alpha": "alpha", "eps": "eps", "weight_decay": "weight_decay", "momentum": "momentum",
                            "centered": "centered"}),
    "adagrad": ("Adagrad", {"lr_decay": "lr_decay", "weight_decay": "weight_decay",
                            "initial_accumulator_value": "initial_accumulator_value", "eps": "eps"}),
    "lamb": ("LAMB", {"beta1": "betas", "beta2": "betas", "eps": "eps", "weight_decay": "weight_decay",
                      "trust_clip": "trust_clip", "always_adapt": "always_adapt"}),
    "adafactor": ("Adafactor", {"eps": "eps", "weight_decay": "weight_decay"}),
    "adamax": ("Adamax", {"beta1": "betas", "beta2": "betas", "eps": "eps", "weight_decay": "weight_decay"}),
    "nadam": ("NAdam", {"beta1": "betas", "beta2": "betas", "eps": "eps", "weight_decay": "weight_decay",
                        "momentum_decay": "momentum_decay", "decoupled_weight_decay": "decoupled_weight_decay"}),
    "radam": ("RAdam", {"beta1": "betas", "beta2": "betas", "eps": "eps", "weight_decay": "weight_decay",
                        "decoupled_weight_decay": "decoupled_weight_decay"}),
    "adadelta": ("Adadelta", {"rho": "rho", "eps": "eps", "weight_decay": "weight_decay"}),
}
OPTIMIZER_OPTIONS = {"momentum", "nesterov", "beta1", "beta2", "eps", "weight_decay", "alpha", "centered",
                     "lr_decay", "initial_accumulator_value", "trust_clip", "always_adapt", "momentum_decay",
                     "decoupled_weight_decay", "rho"}

#: schedule name -> (class, {old option: class parameter}); "lr" marks the class's own rate (set from lr: only
#: OneCycleLR's max_lr, which sets the training's rate as torch's OneCycleLR sets the optimizer's). Audit w673: lane w662
#: removed StepLR's / ExponentialLR's base_lr and the warmup schedules' peak_lr (the rate is the optimizer's lr, written
#: on the optimizer object) and made every schedule take its optimizer first, as torch's: each schedule made here is
#: made over the optimizer made beside it (`rewrite_call`), which configure checks (`_schedule_into`)
SCHEDULES = {
    "step": ("StepLR", {"step_size": "step_size", "gamma": "gamma"}),
    "exponential": ("ExponentialLR", {"gamma": "gamma"}),
    "multi_step": ("MultiStepLR", {"milestones": "milestones", "gamma": "gamma"}),
    "cosine": ("CosineAnnealingLR", {"T_max": "T_max", "eta_min": "eta_min"}),
    "cosine_warm_restarts": ("CosineAnnealingWarmRestarts", {"T_0": "T_0", "T_mult": "T_mult", "eta_min": "eta_min"}),
    "linear_warmup": ("WarmupLinearLR", {"warmup_steps": "warmup_steps", "total_steps": "total_steps"}),
    "one_cycle": ("OneCycleLR", {"lr": "max_lr", "total_steps": "total_steps", "pct_start": "pct_start",
                                 "anneal_strategy": "anneal_strategy", "div_factor": "div_factor",
                                 "final_div_factor": "final_div_factor", "three_phase": "three_phase"}),
    "reduce_on_plateau": ("ReduceLROnPlateau", {"factor": "factor", "patience": "patience",
                                                "threshold": "threshold", "cooldown": "cooldown",
                                                "min_lr": "min_lr"}),
    "linear": ("LinearLR", {"start_factor": "start_factor", "end_factor": "end_factor",
                            "total_iters": "total_iters"}),
    "constant_factor": ("ConstantLR", {"factor": "factor", "total_iters": "total_iters"}),
    "polynomial": ("PolynomialLR", {"total_iters": "total_iters", "power": "power"}),
    "cyclic": ("CyclicLR", {"base_lr": "base_lr", "max_lr": "max_lr", "step_size_up": "step_size_up",
                            "step_size_down": "step_size_down", "mode": "mode", "gamma": "gamma",
                            "scale_mode": "scale_mode"}),
    "warmup_cosine": ("WarmupCosineLR", {"warmup_steps": "warmup_steps", "total_steps": "total_steps",
                                         "eta_min": "min_lr"}),
}
SCHEDULE_OPTIONS = {"step_size", "gamma", "milestones", "T_max", "eta_min", "T_0", "T_mult", "warmup_steps",
                    "total_steps", "pct_start", "anneal_strategy", "div_factor", "final_div_factor", "three_phase",
                    "factor", "patience", "threshold", "cooldown", "min_lr", "cycle_momentum", "start_factor",
                    "end_factor", "total_iters", "power", "base_lr", "max_lr", "step_size_up", "step_size_down",
                    "mode", "scale_fn", "scale_mode"}
#: the old defaults that are None but meant a number (the class needs the number written)
SCHEDULE_NONE_MEANS = {("step", "gamma"): 0.1, ("exponential", "gamma"): 0.1, ("multi_step", "gamma"): 0.1,
                       ("reduce_on_plateau", "factor"): 0.1, ("constant_factor", "factor"): 1.0 / 3.0,
                       ("cyclic", "gamma"): 1.0}
#: the schedules' class defaults where they differ from the old configure defaults (written when the old was default)
SCHEDULE_CLASS_DEFAULTS = {("multi_step", "gamma"): 0.1, ("step", "gamma"): 0.1, ("cyclic", "gamma"): 1.0}
#: the schedule classes' required parameters (core/schema/nn_schedule.json "required": true; CyclicLR's max_lr is
#: required by configure), written whenever the old call has a value for them
REQUIRED_SCHEDULE_PARAMS = ("step_size", "T_max", "T_0", "total_steps", "max_lr", "milestones")


def value_of(v, where):
    """The Python value of an old case value ({key, kind, number / integer / text / tuple / integers})."""
    kind = v.get("kind")
    if kind == "int":
        return int(v.get("integer", 0))
    if kind == "float":
        return float(v.get("number", 0.0))
    if kind == "bool":
        return bool(v.get("integer", v.get("number", 0)))
    if kind == "str":
        return str(v.get("text", ""))
    if kind in ("None", "none"):
        return None
    if kind == "numbers":
        return [float(x) for x in v.get("tuple", [])]
    if kind == "integers":
        return [int(x) for x in v.get("integers", [])]
    raise RewriteError("%s: value %r has a kind this rewrite does not read (%r)" % (where, v.get("key"), kind))


def _same(a, b):
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return float(a) == float(b)
    return a == b


class Ref(str):
    """A "$name" of a state made earlier in the case, given as a make's argument (a schedule's optimizer)."""


class Encoder:
    """The value forms of one file kind: verify tests ("values" with number / integer / text; a made state
    {"key", "ref"}: tools/ops/gen_verify_table.py `calls_lines`) or member cases ("construct" with value; a made state
    {"param", "ref"}: tools/ops/conformance_cases.py `_construct`)."""

    def __init__(self, member_case):
        self.member_case = member_case

    def value(self, key, x):
        if self.member_case:
            return self._construct(key, x)
        if isinstance(x, Ref):
            return {"key": key, "ref": str(x)}
        if x is None:
            return {"key": key, "kind": "None"}
        if isinstance(x, bool):
            return {"key": key, "kind": "bool", "integer": 1 if x else 0}
        if isinstance(x, int):
            return {"key": key, "kind": "int", "integer": x}
        if isinstance(x, float):
            return {"key": key, "kind": "float", "number": x}
        if isinstance(x, str):
            return {"key": key, "kind": "str", "text": x}
        if isinstance(x, list) and all(isinstance(i, int) and not isinstance(i, bool) for i in x):
            return {"key": key, "kind": "integers", "integers": x}
        if isinstance(x, list):
            return {"key": key, "kind": "numbers", "tuple": [float(i) for i in x]}
        raise RewriteError("value %r of %s has no case form" % (x, key))

    def _construct(self, key, x):
        if isinstance(x, Ref):
            return {"param": key, "ref": str(x)}
        if x is None:
            return {"param": key, "kind": "None", "value": None}
        if isinstance(x, bool):
            return {"param": key, "kind": "bool", "value": x}
        if isinstance(x, int):
            return {"param": key, "kind": "int", "value": x}
        if isinstance(x, float):
            return {"param": key, "kind": "float", "value": x}
        if isinstance(x, str):
            return {"param": key, "kind": "str", "value": x}
        if isinstance(x, list) and all(isinstance(i, int) and not isinstance(i, bool) for i in x):
            return {"param": key, "kind": "integers", "value": x}
        if isinstance(x, list):
            return {"param": key, "kind": "numbers", "value": [float(i) for i in x]}
        raise RewriteError("value %r of %s has no case form" % (x, key))

    def make(self, cls, args, name):
        if self.member_case:
            return {"make": {"estimator": cls, "construct": [self.value(k, x) for k, x in args]}, "as": name}
        out = {"make": cls}
        if args:
            out["values"] = [self.value(k, x) for k, x in args]
        out["as"] = name
        return out

    def ref(self, key, name):
        return {"key": key, "ref": name}


def _given(old, key):
    return key in old and not _same(old[key], OLD_DEFAULTS.get(key))


def rewrite_call(call, enc, names, where, constant_lr_torch):
    """[the make calls, the configure call] for one old configure call (module note), or None when it is already in
    the object form."""
    values = call.get("values", [])
    if not isinstance(values, list):
        raise RewriteError("%s: configure's values are not a list" % where)
    if "keywords" in call:
        raise RewriteError("%s: configure with \"keywords\" is not read by this rewrite" % where)
    if any(isinstance(v, dict) and v.get("key") in ("loss", "optimizer") and ("ref" in v or "refs" in v)
           for v in values):
        return None  # already the object form (a refusal case of the object form keeps its planted value)
    if "refusal" in call:
        # audit w673: an old-form call that expects a refusal now meets it at one of the objects' constructions (a
        # GradScaler's growth_factor, a loss's option it does not take) or at configure (autocast): which one is the
        # case author's decision, never this script's guess
        raise RewriteError("%s: a configure call that expects a refusal (%s): write its object form by hand (the "
                           "refusal moves to the make that refuses it, or stays on configure)"
                           % (where, json.dumps(call["refusal"])[:120]))
    old, raw = {}, {}
    for v in values:
        if not isinstance(v, dict) or not isinstance(v.get("key"), str):
            raise RewriteError("%s: a configure value is not {key, ...}" % where)
        extra = set(v) - {"key", "kind", "number", "integer", "text", "tuple", "integers", "ref", "refs"}
        if extra:
            # audit w673: a value read from an earlier call ("from"), flagged or shaped is no literal this script can
            # say again on an object
            raise RewriteError("%s: configure value %r carries %s, which this rewrite does not read"
                               % (where, v["key"], ", ".join(sorted(extra))))
        key = v["key"]
        if key not in OLD_DEFAULTS:
            raise RewriteError("%s: configure option %r is not one of the old signature's" % (where, key))
        if key in ("param_groups", "no_decay") or "ref" in v or "refs" in v:
            raw[key] = v  # passed through as given (a list of ParamGroup refs, a suffix text)
            old[key] = "<given>"
            continue
        old[key] = value_of(v, "%s %s" % (where, key))
    get = lambda k: old.get(k, OLD_DEFAULTS[k])  # noqa: E731
    used = set()
    calls = []

    # ---- the loss
    loss_name = get("loss")
    if loss_name not in LOSSES:
        raise RewriteError("%s: loss %r has no loss class" % (where, loss_name))
    cls, reads = LOSSES[loss_name]
    args = []
    reduction = get("reduction")
    used.add("reduction")
    if reduction == "batchmean" and loss_name != "kl_div":
        raise RewriteError("%s: reduction='batchmean' with loss %r (only KLDivLoss takes it)" % (where, loss_name))
    if reduction not in ("mean", "sum", "batchmean"):
        raise RewriteError("%s: reduction %r has no loss-object form" % (where, reduction))
    if reduction != "mean":
        args.append(("reduction", reduction))
    for opt, param in reads.items():
        used.add(opt)
        if opt == "ignore_index" and get(opt) is None:
            continue  # audit w673: the old form read None as torch's -100, the loss classes' default
        if _given(old, opt):
            x = get(opt)
            if opt == "weight" and not isinstance(x, list):
                raise RewriteError("%s: weight is not a list of numbers" % where)
            args.append((param, x))
    names["n"] += 1
    n = names["n"]
    loss_ref = "$cfg_loss_%d" % n
    calls.append(enc.make(cls, args, loss_ref))

    # ---- the optimizer
    opt_name = get("optimizer")
    if opt_name not in OPTIMIZERS:
        raise RewriteError("%s: optimizer %r has no optimizer class" % (where, opt_name))
    cls, reads = OPTIMIZERS[opt_name]
    args = [("lr", float(get("lr")))]
    used.add("lr")
    betas_given = False
    for opt, param in reads.items():
        used.add(opt)
        if param == "betas":
            betas_given = betas_given or _given(old, opt)
            continue
        if opt_name == "momentum" and opt == "momentum":
            m = get("momentum")
            if m is not None and float(m) == 0.0 and get("nesterov"):
                # audit w673: the old 'momentum' at momentum 0 with nesterov kept the Nesterov flag word; SGD(momentum=0)
                # is configure's plain 'sgd' (and torch refuses nesterov without momentum): not the same words
                raise RewriteError("%s: optimizer 'momentum' with momentum=0 and nesterov=True has no SGD form"
                                   % where)
            args.append(("momentum", 0.9 if m is None else float(m)))
            continue
        if _given(old, opt):
            x = get(opt)
            if opt_name == "adafactor" and opt == "eps":
                x = [float(x), 1e-3]  # torch's eps pair (eps1, eps2); the fit's eps is eps1
            args.append((param, x))
        elif opt == "weight_decay" and cls == "AdamW":
            args.append(("weight_decay", 0.0))  # AdamW's class default 0.01; the old configure default was 0
    if betas_given:
        args.append(("betas", [float(get("beta1")), float(get("beta2"))]))
    if opt_name == "lamb":
        used.add("max_grad_norm")
        mgn = get("max_grad_norm")
        if mgn is None:
            args.append(("max_grad_norm", None))
        elif mgn != "auto" and not _same(mgn, 1.0):
            args.append(("max_grad_norm", float(mgn)))
    opt_ref = "$cfg_opt_%d" % n
    calls.append(enc.make(cls, args, opt_ref))

    # ---- the schedule
    sched_name = get("schedule")
    used.add("schedule")
    sched_ref = None
    if sched_name != "constant":
        if sched_name not in SCHEDULES:
            raise RewriteError("%s: schedule %r has no schedule class" % (where, sched_name))
        if sched_name == "constant_factor" and not constant_lr_torch:
            raise RewriteError("%s: schedule 'constant_factor' is torch's ConstantLR(factor, total_iters), whose class "
                               "task O makes (the schema's ConstantLR has no factor yet): run this rewrite after task O"
                               % where)
        if sched_name in ("one_cycle", "cyclic") and get("cycle_momentum") is not False:
            raise RewriteError("%s: %s with cycle_momentum=True (the old form refused it) has no object form"
                               % (where, sched_name))
        used.add("cycle_momentum")
        if sched_name == "cyclic" and get("scale_fn") is not None:
            raise RewriteError("%s: cyclic with a scale_fn (the old form refused it) has no object form" % where)
        used.add("scale_fn")
        cls, reads = SCHEDULES[sched_name]
        args = [("optimizer", Ref(opt_ref))]  # audit w673: torch's schedules take their optimizer first (lane w662)
        for opt, param in reads.items():
            used.add(opt)
            if opt == "lr":
                args.append((param, float(get("lr"))))
                continue
            x = get(opt)
            if x is None and (sched_name, opt) in SCHEDULE_NONE_MEANS:
                x = SCHEDULE_NONE_MEANS[(sched_name, opt)]
                if (sched_name, opt) in SCHEDULE_CLASS_DEFAULTS and _same(x, SCHEDULE_CLASS_DEFAULTS[(sched_name,
                                                                                                         opt)]):
                    continue
                args.append((param, x))
                continue
            # a parameter the class requires (StepLR's step_size, CosineAnnealingLR's T_max, ...) is always written
            if _given(old, opt) or x is not None and param in REQUIRED_SCHEDULE_PARAMS:
                args.append((param, x))
        if sched_name in ("cyclic", "one_cycle"):
            # both classes default to torch's cycle_momentum=True, which configure refuses (the old form's only served
            # value is False); audit w673: OneCycleLR was missing here, so every rewritten one_cycle call was refused
            args.append(("cycle_momentum", False))
        sched_ref = "$cfg_sched_%d" % n
        calls.append(enc.make(cls, args, sched_ref))
    else:
        used.add("cycle_momentum")
        used.add("scale_fn")

    # ---- the GradScaler
    used |= {"grad_scaler", "init_scale", "growth_factor", "backoff_factor", "growth_interval"}
    scaler_ref = None
    if get("grad_scaler"):
        args = [(k, get(k)) for k in ("init_scale", "growth_factor", "backoff_factor", "growth_interval")
                if _given(old, k)]
        scaler_ref = "$cfg_scaler_%d" % n
        calls.append(enc.make("GradScaler", args, scaler_ref))

    # ---- configure's own keywords
    out_values = [enc.ref("loss", loss_ref), enc.ref("optimizer", opt_ref)]
    if sched_ref:
        out_values.append(enc.ref("scheduler", sched_ref))
    if opt_name != "lamb":
        used.add("max_grad_norm")
        mgn = get("max_grad_norm")
        if mgn not in ("auto", None):
            out_values.append(Encoder(False).value("max_grad_norm", float(mgn)))
    for k in PASS_THROUGH:
        used.add(k)
        if k in raw:
            out_values.append(raw[k])
        elif k in old:
            out_values.append(Encoder(False).value(k, old[k]))
    if scaler_ref:
        out_values.append(enc.ref("grad_scaler", scaler_ref))

    # ---- every option given must have been said by an object or by configure
    for k in old:
        if k in ("loss", "optimizer"):
            continue
        if k not in used and _given(old, k):
            raise RewriteError("%s: option %s=%r is not read by the loss %r, the optimizer %r or the schedule %r and "
                               "differs from its default (the object form cannot say it)"
                               % (where, k, old[k], loss_name, opt_name, sched_name))
    # the configure call keeps its keys in their order ("method", "on", ... as written), its values replaced
    ordered = {key: (out_values if key == "values" else val) for key, val in call.items()}
    if "values" not in ordered:
        ordered["values"] = out_values
    return calls + [ordered]


def _call_end(text, start):
    """The index just past the JSON object starting at text[start] ('{')."""
    depth, i, in_str = 0, start, False
    while i < len(text):
        ch = text[i]
        if in_str:
            if ch == "\\":
                i += 2
                continue
            if ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "{" or ch == "[":
            depth += 1
        elif ch == "}" or ch == "]":
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    raise RewriteError("an unterminated configure call at offset %d" % start)


def _where_name(text, start):
    """The lane or case name nearest before `start` (for the failure's words)."""
    found = list(re.finditer(r'"(?:lane|name)"\s*:\s*"([^"]*)"', text[:start]))
    return found[-1].group(1) if found else "?"


#: a call written in json.dump's indented form: "{", a newline, then its first key on the next line (audit w673:
#: capi/tests/member_cases_conv_c.json is indented one space a level; its calls are rewritten in that form)
INDENTED_CALL = re.compile(r'\{[ \t]*\n([ \t]*)"')


def _call_texts(new, original, lead):
    """The texts of the rewritten calls, in the original call's layout: json.dump's indented form (the original's
    indent unit, every line after the first at `lead`) when the original was written so, else one line each."""
    m = INDENTED_CALL.match(original)
    if m is None:
        return [json.dumps(c, ensure_ascii=False) for c in new]
    unit = max(1, len(m.group(1)) - len(lead))
    return [json.dumps(c, ensure_ascii=False, indent=unit).replace("\n", "\n" + lead) for c in new]


def rewrite_text(text, path, constant_lr_torch=False, stats=None):
    """(new text, count of calls rewritten, failures) for one file's text; `stats` (a dict, optional) gets "found",
    the configure calls of either form."""
    member_case = "/capi/tests/" in str(path).replace("\\", "/")
    enc = Encoder(member_case)
    used = [int(m.group(1)) for m in NAME_RE.finditer(text)]
    names = {"n": max(used) if used else 0}
    out, last, count, failures, found = [], 0, 0, [], 0
    for m in CALL_START.finditer(text):
        start = m.start()
        if start < last:
            continue
        found += 1
        end = _call_end(text, start)
        where = "%s: %s, configure call at line %d" % (path, _where_name(text, start), text.count("\n", 0, start) + 1)
        try:
            call = json.loads(text[start:end])
            new = rewrite_call(call, enc, names, where, constant_lr_torch)
        except (RewriteError, ValueError, TypeError) as error:
            failures.append(str(error) if isinstance(error, RewriteError) else "%s: %s" % (where, error))
            continue
        if new is None:
            continue
        line_start = text.rfind("\n", 0, start) + 1
        lead = text[line_start:start]
        sep = (",\n" + lead) if lead.strip() == "" else ", "
        out.append(text[last:start])
        out.append(sep.join(_call_texts(new, text[start:end], lead if lead.strip() == "" else "")))
        last = end
        count += 1
    out.append(text[last:])
    if stats is not None:
        stats["found"] = found
    return "".join(out), count, failures


def target_files(root=SRC):
    files = [root / "core" / "schema" / "verify_lanes.json"]
    files += sorted((root / "core" / "schema" / "verify_lanes.d").glob("*.json"))
    files += sorted((root / "capi" / "tests").glob("member_cases*.json"))
    return [f for f in files if f.is_file() and CALL_START.search(f.read_text())]


def constant_lr_is_torch(root=SRC):
    """Whether the schema's ConstantLR is torch's (it takes `factor`: task O's class)."""
    path = root / "core" / "schema" / "nn_schedule.json"
    if not path.is_file():
        return False
    doc = json.loads(path.read_text())
    for e in doc.get("estimators", []):
        if e.get("name") == "ConstantLR":
            return any(p.get("name") == "factor" for p in e.get("params", []))
    return False


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true", help="report the calls to rewrite; change nothing")
    ap.add_argument("--dry-run", action="store_true",
                    help="per file: configure calls found, rewritten and failed, then every failure; change nothing "
                         "(exit 2 when a call fails, else 0)")
    ap.add_argument("--root", default=str(SRC), help="the source tree (default: this checkout's src)")
    args = ap.parse_args(argv)
    root = Path(args.root)
    torch_constant = constant_lr_is_torch(root)
    results, failures, total = [], [], 0
    for path in target_files(root):
        text = path.read_text()
        stats = {}
        new, count, fails = rewrite_text(text, path.relative_to(root.parent) if root.parent in path.parents
                                         else path, torch_constant, stats)
        failures += fails
        results.append((path, text, new, count, stats.get("found", 0), len(fails)))
        total += count
    if args.dry_run:
        # audit w673: the summary the orchestrator reads before the unattended run at the merge
        print("found  rewritten  failed  file")
        for path, _text, _new, count, found, failed in results:
            print("%5d  %9d  %6d  %s" % (found, count, failed, path))
        print("%5d  %9d  %6d  total" % (sum(r[4] for r in results), total, len(failures)))
        for f in failures:
            print("FAIL " + f)
        return 2 if failures else 0
    for path, _text, _new, count, _found, _failed in results:
        print("%5d  %s" % (count, path))
    print("%5d  configure calls in the old form" % total)
    if failures:
        for f in failures:
            print("FAIL " + f, file=sys.stderr)
        print("%d configure call(s) cannot be rewritten; nothing was written" % len(failures), file=sys.stderr)
        return 2
    if args.check:
        return 1 if total else 0
    for path, _text, new, count, _found, _failed in results:
        if count:
            path.write_text(new)
    return 0


if __name__ == "__main__":
    sys.exit(main())
