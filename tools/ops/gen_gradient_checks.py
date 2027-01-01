#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE GENERATED GRADIENT CHECKS: for every function that has a derivative rule and a call the library admits, a verify test that sets the
rule's gradient beside a numerical one that no rule enters, and states that they agree (lane w1376; AGENTS.md "Every operation says what
it can do": "a gradient where one is defined"). A rule is checked whoever wrote it and however: one derived from its function's own formula
(src/autograd/function_rule_state.mojo), one of a table, one written by hand. The check is the library's own
(`differentiate.check_gradient`, docs/families/differentiate.md): nothing here computes a derivative.

    python3 tools/ops/gen_gradient_checks.py                 write the tests, a file a domain, and the arm's row
    python3 tools/ops/gen_gradient_checks.py --check         rc 1 with a line "GRADIENT <file> ..." per file that is not what this writes
    python3 tools/ops/gen_gradient_checks.py --why FILE      write FILE, a line per function with a rule and without a test: path, what, why

WHAT IS WRITTEN
  src/core/schema/verify_lanes.d/gradient_gen_<domain>.json    the tests; no other file of that name is kept
  tools/identity_lanes/coverage_sabotage.tsv                   between the two marks (MARKS), ONE arm (ARM): a derivative rule with a wrong
                                                               constant, which the test of its function must then refuse

A TEST, identity.gradient.<path> (the functions of one law together, at most GROUP_MOST of them, as the residency tests group them):
  the case's arrays as tensors of a session that records nothing; the function called on them as a node (Session.function); its answer y
  made ONE number, f = sum(y) + sum(y y); the program from the tensors to f captured, saved and given to a UserObjective; then
  differentiate.check_gradient(f, x) at the case's own numbers. x holds the arrays that the rule gives a gradient in (its variables, in the
  program's order, flattened); the other arrays are `args`, whose derivatives check_gradient does not take.
WHY f. A check of sum(y) alone sees the Jacobian's column sums; with sum(y y) each element of y weighs 1 + 2 y, its own number, so a rule
  that is wrong in one element of the answer and right in the sum is seen. One number keeps the answer's extents out of this tool: the
  gradient has as many numbers as x, which the case states.
WHAT IT STATES: `agrees` is 1 for every variable. check_gradient decides it: |autodiff - df| <= atol + rtol |df| with its defaults
  (1e-5 and 1e-3, torch.autograd.gradcheck's), autodiff the reverse sweep through the rule in float32, df central differences of the
  program's values under a 64-bit stencil.
THE STEP, AND WHY THE TOLERANCE HOLDS (STEP): the ladder starts at h = 2^-6 and halves it. The stencil of order 8 leaves h^8 |f^(9)| / 9!
  beside df, nothing in float32; what is left is the rounding of f, a float32 number: 2^-24 |f| / h = 4e-6 |f| at the first step, under
  rtol |df| = 1e-3 |df| wherever |f| is not hundreds of times |df|. A step of 2^-6 also keeps a default case's numbers inside the
  function's domain where SciPy's 1/2 would leave it. Where a check decides nothing (a kink at the case's own numbers, a domain's edge
  closer than the step, a value hundreds of times its slope) the function is a row of LISTED, with why: a row whose function has no test
  any more fails this tool.

WHERE THE CALLS COME FROM: tools/ops/gen_residency_tests.py `function_call` (the lane "defaults" of src/capi/tests/conformance.d: a case
an operation at its default settings, on a handful of numbers), with what it found of the rule (`Call.leaves`: the real arrays of the
arguments the rule's words list). So a function has a gradient check exactly where it can have a residency test of its backward.

THE CLASSES (identity.gradient.<Class>: a check each of its methods of METHODS and of its fitted attributes that have a rule): the class
made at its default case's construction and fitted INSIDE the saved program (a saved program holds its estimators: src/autograd/
program_save.mojo), then the method called, or the attribute read, as nodes. The variables are the method's arrays that its rule gives a
gradient in (its X); for a rule through the fit (a fitted attribute, a form of tools/ops/gen_catalog.py THROUGH_FIT) they are the fit's
own real arrays, and every other array is `args`. A ladder's point is then a fit: MOST bounds it.

WHERE NO TEST IS WRITTEN, `Untested` says why, and --why lists it (the residency generator's words, and):
  no rule   the rule gives no gradient in an array of the case (its words list none that the case gives as real numbers)
  whole     an array of the case holds whole numbers or complex pairs: a UserObjective's program takes real inputs
  size      the case has more than MOST variables: a check costs a ladder a variable
  listed    tools/ops/gradient_checks_listed.tsv: path, why (a tab between)

SECOND ORDER (lane w1401), identity.gradient.second.<path>: for every function whose rule can itself be differentiated in an argument
(tools/ops/rule_readers.py `twice_arguments`: what the capability report's `twice_differentiable` says), the same program checked with
check_gradient(mode='forward'): autodiff is then the Jacobian by COLUMNS, each the replay's product J e_j, which is the pull of the
pull: the function's derivative rule run as recorded operations and differentiated a second time (src/autograd/pull_recorded.mojo). It
stands beside the same central differences. The variables are the function's arrays in the arguments `twice_arguments` names; every
other array is `args`. So a function the report counts as twice differentiable has a test that differentiates its rule, and a rule
the double pull refuses shows as a refusal in words at the first run (a row of LISTED with the path "second:<path>" takes it out).
  THROUGH Program.grad (lane w1418), identity.gradient.second.grad.<path>: the same functions by the other door. The first-order test's
  program p (the tensors to the one number f) is differentiated INTO A PROGRAM, g = Program.grad(p) in one variable tensor: g answers
  the rule's first-order gradient in that tensor, and holds the pull of p as one operation (src/autograd/program_pull.mojo), so g is a
  program a solver can be handed. g is saved, given to a UserObjective and checked by check_gradient in its default mode: check_gradient
  takes a program of several values (it is a Jacobian's check: src/differentiate/admit.mojo, DK_JACOBIAN), so `agrees` holds one entry
  for each value of g and each variable: that block of the HESSIAN of f, the reverse sweep through the pull (the rule's backward
  recorded and differentiated again) beside central differences of g's own values. A check a variable tensor; x is every variable, so
  the blocks between two tensors are checked too. Where the forward mode states that the rule's pull can be pulled again, this states
  the VALUE of the second derivative. A function whose variables hold more than GRAD_MOST numbers has the forward-mode test alone;
  a row of LISTED with the path "second-grad:<path>" takes a function's test out.

THESE FILES ARE NO OTHER GENERATOR'S INPUT: tools/ops/gen_residency_tests.py leaves them out of the tests it reads for recipes (GENERATED
there), or a check's program would become the shortest recipe of UserObjective and its files would follow this tool's.

DETERMINISTIC: the order is the paths' byte order; no date, commit or measured number is written. PARALLEL: the residency generator's own
reading of the cases and the tests (fork_map.py), then the functions over the cores.
RUN IT AFTER gen_function_schema.py (it writes the cases) and run gen_verify_table.py again where it changed a file."""
import argparse
import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import capability_facts  # noqa: E402  (what an answer holds)
import fork_map  # noqa: E402
import gen_catalog  # noqa: E402  (a class's path, which forms are rules through a fit, the arrays a method's rule gives a gradient in)
import gen_residency_tests as R  # noqa: E402  (the library read once, a function's call at its default case, a test's calls)
import rule_readers  # noqa: E402  (the arguments a rule can be differentiated a second time in)
from adapter_templates import views  # noqa: E402
from residency_calls import Untested, leaves_in  # noqa: E402

LANES = "src/core/schema/verify_lanes.d"
PREFIX = "gradient_gen_"
LISTED = "tools/ops/gradient_checks_listed.tsv"
ARMS = "tools/identity_lanes/coverage_sabotage.tsv"
#: the lines of ARMS between which this file's row stands
MARKS = ("# BEGIN gradient arms, WRITTEN BY tools/ops/gen_gradient_checks.py; do not edit", "# END gradient arms")
#: the arm: its name, its patch (a rule's slope, halved), and the function whose test must refuse it: one that the first run of this
#: tool checked (special.erf, the first choice, had no check then: its answer is read by no operation in the residency generator's
#: terms, so that generator found it no leaves; `rule_leaves` below finds them since)
ARM = ("gradient-rule-halved", "autograd/sabotage/w1376_gammainc_rule_halved.patch", "special.gammainc")
NAME = "identity.gradient."
#: the most variables of one check (a ladder a variable, each of its points a call of the function)
MOST = 16
#: the ladder's first step (module note, THE STEP)
STEP = 0.015625
CHECK = "differentiate.check_gradient"
#: the second-order tests (module note, SECOND ORDER): what stands in their name, the mode their check is asked with, and what stands
#: before a path in LISTED to take its second-order test out
SECOND = "second."
MODE = "forward"
LISTED_SECOND = "second:"
#: the second-order tests through Program.grad (module note, THROUGH Program.grad): what `gradient_lane` is asked for them (no mode of
#: the check: it runs in its default one), what stands in their name, what stands before a path in LISTED to take one out, and the
#: most numbers the variables of one may hold (a check a variable tensor, a ladder a variable in each, every point of it a run of a
#: program that replays the function and pulls through it)
GRAD = "grad"
SECOND_GRAD = "second.grad."
LISTED_GRAD = "second-grad:"
GRAD_MOST = 8


def second_of(made, twice):
    """(the call, its variables, its other tensors) of a second-order check from a first-order one `made`: the variables are the call's
    tensors in the arguments `twice` names (those its rule can be differentiated a second time in), among those the first-order check
    moves; None where there is none."""
    call, variables, _ = made
    own = sorted({p for name, value in call.arguments.items() if name in twice for p in R.places(value) if p in variables})
    if not own:
        return None
    return call, own, [k for k in range(len(call.tensors)) if k not in own]


#: lane w1439: the words a seed or a generator is named by (autograd/program_calls.mojo `signature_takes_seed`; tools/ops/
#: gen_function_schema.py DRAW_WORDS)
DRAW_WORDS = ("seed", "random", "rng", "generator")


def varies(lib, call):
    """Whether Program.grad refuses a program that makes `call` (autograd/program_derive.mojo `_call_varies`, lane w1439): its
    function's row says "process_state", or the function takes a seed or a generator (a parameter whose name holds one of
    DRAW_WORDS) and THE CALL states none (the argument is left out or None), or a name of its answers or its signature holds such a
    word while no parameter does. A call that STATES its seed is a fixed function of its inputs and keeps its test. A call that is
    refused keeps its second-order test in the forward mode and has none through Program.grad."""
    f = lib.functions.get(call.path) or {}
    if f.get("process_state"):
        return True
    taken = [str(x.get("name") or "") for key in ("params", "arrays") for x in (f.get(key) or []) if isinstance(x, dict)]
    seeds = [name for name in taken if any(word in name for word in DRAW_WORDS)]
    if seeds:
        return any(call.arguments.get(name) is None for name in seeds)
    others = [str(x.get("name") or "") for x in (f.get("outputs") or []) if isinstance(x, dict)]
    if isinstance(f.get("signature"), str):
        others.append(f["signature"])
    return any(word in name for name in others for word in DRAW_WORDS)


def grad_size(made):
    """How many numbers the variables of a second-order check hold."""
    call, variables, _ = made
    return sum(math.prod(call.tensors[k].shape) for k in variables)


def rule_leaves(lib, call):
    """The tensors of `call` that its function's rule gives a gradient in, where the residency generator found none: it looks for
    them only where an operation of the session reads the call's answer in ITS test (tools/ops/residency_calls.py `function_answer`),
    which no operation does for a ufunc's answer (the first run of this tool: 1,058 functions with a rule and "no rule" here, every
    one-array special function and 389 functions of the laws among them). Here the answer is read by the check's own sum, whatever
    that generator does with it: the function's first answer has to hold real numbers, and its rule's words have to list an
    argument that the case gives."""
    f = lib.functions.get(call.path) or {}
    if not f.get("signature") or "formed on the host" in (f.get("doc") or ""):
        return []
    answers = gen_catalog.answers(f)
    if not answers or capability_facts.answer_sort(answers[0]) != "real":
        return []
    return leaves_in(call, lib.served(call.path, [s["name"] for s in f["signature"]]))


def checked(lib, path):
    """The Call of function `path` whose rule can be checked at its default-settings case, with the tensors in the program's order:
    (the call, its variables, its other tensors), the last two as places among `call.tensors`."""
    call = R.function_call(lib, path)
    call.leaves = call.leaves or rule_leaves(lib, call)
    if not call.leaves:
        raise Untested("no rule", "its rule gives no gradient in an array that its case gives as real numbers")
    if any(t.dtype != "F32" or t.pairs for t in call.tensors):
        raise Untested("whole", "an array of its case holds whole numbers or complex pairs")
    variables = sorted(set(call.leaves))
    others = [k for k in range(len(call.tensors)) if k not in variables]
    if sum(math.prod(call.tensors[k].shape) for k in variables) > MOST:
        raise Untested("size", "its case has more than %d variables" % MOST)
    if any(isinstance(x, str) for k in range(len(call.tensors)) for x in call.tensors[k].data):
        raise Untested("form", "an array of its case holds a number that is none (nan, inf)")
    return call, variables, others


def flat(tensors, places):
    """The elements of the tensors `places` of `tensors`, one after another."""
    return [float(x) for k in places for x in tensors[k].data]


class Member:
    """One check of a class: its Fitted `x` (the construction and the fit at the default case), and what is differentiated: the method's
    Call `answer`, or (None) the fitted attribute `attribute`. `of_fit`: the rule is through the fit, so the variables are the fit's own
    real arrays; else they are `variables`, places among the method's tensors."""

    def __init__(self, path, x, answer, attribute, of_fit, variables):
        self.path, self.x, self.answer, self.attribute, self.of_fit, self.variables = path, x, answer, attribute, of_fit, list(variables)

    def tensors(self):
        """(every tensor of the check: the fit's, then the method's; the places of the variables among them; of the others)."""
        fit, own = self.x.fit.tensors, self.answer.tensors if self.answer is not None else []
        variables = list(range(len(fit))) if self.of_fit else [len(fit) + k for k in self.variables]
        return fit + own, variables, [k for k in range(len(fit) + len(own)) if k not in variables]

    def said(self):
        if self.of_fit:
            return "what %s was fitted on, of %s" % (self.x.name, self.path)
        names = [k for k, v in self.answer.arguments.items() if set(R.places(v)) & set(self.variables)]
        return "%s of %s" % (" and ".join(names), self.path)


#: the methods of a class whose rules are checked, each where the default cases hold a fit and that method
METHODS = ("predict", "transform", "score", "decision_function", "predict_proba", "predict_log_proba", "score_samples",
           "inverse_transform")


def real(tensors):
    return all(t.dtype == "F32" and not t.pairs and not any(isinstance(x, str) for x in t.data) for t in tensors)


def class_checks(lib, e, listed):
    """([the Members of class `e` (its plan) that have a check], [(a path, what, why)] of its ruled methods and attributes without one)."""
    name, found, left = e["name"], [], []
    methods = {m["name"]: m for m in e["methods"]}
    ruled = sorted(p[len(name) + 1:] for p in lib.ruled if p.startswith(name + ".") and p.count(".") == 1)
    for word in ruled:
        path = "%s.%s" % (name, word)
        try:
            if path in listed:
                raise Untested("listed", listed[path])
            if word in methods and word not in METHODS:
                raise Untested("form", "a method this tool writes no check of (METHODS)")
            of_fit = lib.forms.get(path) in gen_catalog.THROUGH_FIT
            x = R.fitted(lib, e, (word,) if word in methods else ())
            if word in methods and (x.answer is None or x.answer.path != path):
                raise Untested("no case", "the case file has no plain case of its fit and this method")
            answer = x.answer if word in methods else None
            variables = [] if of_fit or answer is None else leaves_in(answer, set(gen_catalog.gradient_inputs(methods[word])))
            member = Member(path, x, answer, None if word in methods else word, of_fit or answer is None, variables)
            tensors, moved, _ = member.tensors()
            if not moved:
                raise Untested("no rule", "its rule gives no gradient in an array that its case gives as real numbers")
            if not real(tensors):
                raise Untested("whole", "an array of its case holds whole numbers, complex pairs or a number that is none")
            if sum(math.prod(tensors[k].shape) for k in moved) > MOST:
                raise Untested("size", "its case has more than %d variables" % MOST)
            found.append(member)
        except Untested as why:
            left.append((path, why.what, why.why))
    return found, left


def member_calls(t, m, slug):
    """The calls of one class's check into the test `t`: the class made, fitted, and its method called (or its attribute read)."""
    tensors, variables, others = m.tensors()
    given = [t.tensor(x) for x in tensors]
    fit = len(m.x.fit.tensors)
    made_ = t.node(m.x.name, {"@new": m.x.settings}, [], answered=True)
    state = t.node(m.x.fit.path, R.with_state(m.x.fit.arguments), [made_] + given[:fit], answered=True)
    if m.answer is not None:
        y = t.node(m.answer.path, R.with_state(m.answer.arguments), [state] + given[fit:], answered=True)
    else:
        y = t.node(m.path, {"@state": {"@input": 0}}, [state], answered=True)
    return checked_value(t, y, given, tensors, variables, others, slug)


def check_calls(t, made, slug, mode=None):
    """The calls of one function's check into the test `t`; the check's own call is returned, not appended."""
    call, variables, others = made
    given = [t.tensor(x) for x in call.tensors]
    y = t.node(call.path, call.arguments, given, answered=True)
    return checked_value(t, y, given, call.tensors, variables, others, slug, mode)


def captured(t, y, given, variables, others):
    """From the answer `y` of the node under check: the one number, and the program from the tensors `given` (the variables first) to
    it, captured; its name."""
    plain = t.operation("sum", {"key": "input", "ref": y})
    squares = t.operation("mul", {"key": "input", "ref": y}, {"key": "other", "ref": y})
    weighed = t.operation("sum", {"key": "input", "ref": squares})
    both = t.operation("add", {"key": "input", "ref": plain}, {"key": "other", "ref": weighed})
    one = t.operation("reshape", {"key": "input", "ref": both}, {"key": "shape", "kind": "integers", "integers": [1]})
    program = t.name("p")
    t.calls.append({"method": "capture", "values": [{"key": "inputs", "ref": given[k]} for k in variables + others]
                    + [{"key": "outputs", "ref": one}], "as": program})
    return program


def objective_of(t, program, saved):
    """`program` saved at `saved` and given to a UserObjective; its name."""
    objective = t.name("u")
    t.calls.append({"on": program, "method": "save", "values": [{"key": "path", "kind": "str", "text": saved}]})
    t.calls.append({"make": "UserObjective", "values": [{"key": "program", "kind": "str", "text": saved}], "as": objective})
    return objective


def check_call(objective, x, args, mode=None):
    """The check's own call: `objective` at the variables' numbers `x`, the other arrays' numbers `args`."""
    arrays = [{"key": "x", "dtype": "F64", "shape": [len(x)], "data": x}]
    if args:
        arrays.append({"key": "args", "dtype": "F64", "shape": [len(args)], "data": args})
    arrays.append({"key": "initial_step", "dtype": "F64", "shape": [1], "data": [STEP]})
    values = [{"key": "f", "ref": objective}]
    if mode:
        values.append({"key": "mode", "kind": "str", "text": mode})
    return {"function": CHECK, "digest": True, "values": values, "arrays": arrays}


def checked_value(t, y, given, tensors, variables, others, slug, mode=None):
    """From the answer `y` of the node under check: the one number, the saved program over the tensors `given` (the variables first),
    the UserObjective, and the check's own call with how many variables it has (the call is returned, not appended). `mode`: the
    check's mode where it is not the default ('forward': module note, SECOND ORDER)."""
    objective = objective_of(t, captured(t, y, given, variables, others), "{verify_dir}/gradient-%s.prog" % slug)
    x = flat(tensors, variables)
    return check_call(objective, x, flat(tensors, others), mode), len(x)


def grad_calls(t, made, slug):
    """The calls of one function's second-order checks THROUGH Program.grad into the test `t` (module note, SECOND ORDER, THROUGH
    Program.grad): the check's program captured once; then, a variable tensor, Program.grad of it in that tensor, that program saved
    and given to a UserObjective, and the check's own call in its default mode. [(a check's own call, how many values it states: the
    tensor's numbers times the variables', one for each entry of that block of the Hessian)]; the calls are returned, not appended."""
    call, variables, others = made
    given = [t.tensor(x) for x in call.tensors]
    y = t.node(call.path, call.arguments, given, answered=True)
    program = captured(t, y, given, variables, others)
    x, args = flat(call.tensors, variables), flat(call.tensors, others)
    out = []
    for place, k in enumerate(variables):
        gradient = t.name("g")
        t.calls.append({"on": program, "method": "grad", "values": [{"key": "argnums", "kind": "int", "integer": place}], "as": gradient})
        objective = objective_of(t, gradient, "{verify_dir}/gradient-%s-%d.prog" % (slug, place))
        out.append((check_call(objective, x, args), math.prod(call.tensors[k].shape) * len(x)))
    return out


def agrees(count):
    return [{"name": "agrees", "values": [1] * count, "atol": 0}]


NOTE = ("The derivative rule of %s beside a numerical derivative, at the default-settings case: the answer y of each as one number, "
        "sum(y) + sum(y y), in a saved program; differentiate.check_gradient in %s. The tamper moves the first check's x.")
SOURCE = ("By definition of differentiate.check_gradient: agrees is 1 where |autodiff - df| <= 1e-5 + 1e-3 |df|, autodiff the reverse sweep "
          "through the rule, df central differences of the program under a 64-bit stencil from a step of 2^-6, which leaves 2^-24 |f| / h = "
          "4e-6 |f| of float32's rounding and nothing of the stencil's order (tools/ops/gen_gradient_checks.py THE STEP). A rule is right "
          "where the two agree; the count of 1s is the count of the case's variables.")


NOTE_SECOND = ("The derivative rule of %s differentiated a second time, at the default-settings case: the answer y of each as one number, "
               "sum(y) + sum(y y), in a saved program; differentiate.check_gradient(mode='forward') in %s: the Jacobian by columns, each "
               "the pull of the pull through the rule, beside the numerical one. The tamper moves the first check's x.")
SOURCE_SECOND = ("By definition of differentiate.check_gradient: agrees is 1 where |autodiff - df| <= 1e-5 + 1e-3 |df|. With mode='forward' "
                 "autodiff is J e_j for each variable j, the gradient in the seed w of sum((J' w) e_j): the rule's backward program run as "
                 "recorded operations and differentiated again (src/autograd/pull_recorded.mojo); df is the same central differences as the "
                 "first-order test's (tools/ops/gen_gradient_checks.py THE STEP). A rule can be differentiated a second time where the two "
                 "agree; the count of 1s is the count of the variables in the arguments tools/ops/rule_readers.py twice_arguments names.")


NOTE_GRAD = ("The derivative rule of %s differentiated a second time through Program.grad, at the default-settings case: the answer y of "
             "each as one number, sum(y) + sum(y y), in a program; Program.grad of it in each variable tensor, saved; "
             "differentiate.check_gradient of that gradient's program in %s: a block of the Hessian beside the numerical one. The tamper "
             "moves the first check's x.")
SOURCE_GRAD = ("By definition of differentiate.check_gradient: agrees is 1 where |autodiff - df| <= 1e-5 + 1e-3 |df|. The program checked is "
               "Program.grad of the first-order test's program in one of its variable tensors: its values are the rule's first-order "
               "gradient, and it holds the pull of that program as one operation (src/autograd/program_pull.mojo). autodiff is the "
               "reverse sweep through that pull, the rule's backward program recorded and differentiated again; df is central differences "
               "of the gradient's own values from a step of 2^-6 (tools/ops/gen_gradient_checks.py THE STEP). The two agree where the "
               "second derivative through the rule is the derivative of its first; the count of 1s is the tensor's numbers times the "
               "variables'.")


def said(made):
    if isinstance(made, Member):
        return made.said()
    call, variables, _ = made
    names = [k for k, v in call.arguments.items() if set(R.places(v)) & set(variables)]
    return "%s of %s" % (" and ".join(names), call.path)


def gradient_lane(name, held, mode=None):
    """The test of the functions `held` [(a Call, its variables, its others)]: a check each, the first one the test's own expectation.
    `mode` (functions alone): the second-order test, each check asked with that mode (module note, SECOND ORDER); GRAD: the
    second-order test through Program.grad, a check a variable tensor of each function."""
    own = (SECOND_GRAD if mode == GRAD else SECOND if mode else "") + name
    t, first = R.Text(slug=R.slug_of(own)), None
    for k, made in enumerate(held):
        slug = "%s-%d" % (R.slug_of(own), k)
        if isinstance(made, Member):
            pairs = [member_calls(t, made, slug)]
        elif mode == GRAD:
            pairs = grad_calls(t, made, slug)
        else:
            pairs = [check_calls(t, made, slug, mode)]
        for check, count in pairs:
            if first is None:
                first, check = count, dict(check, tamper=True)
            else:
                check = dict(check, expect=agrees(count))
            t.calls.append(check)
    note, source = (NOTE_GRAD, SOURCE_GRAD) if mode == GRAD else (NOTE_SECOND, SOURCE_SECOND) if mode else (NOTE, SOURCE)
    return {"lane": NAME + own, "profile": "identity",
            "note": note % (", ".join(m.path if isinstance(m, Member) else m[0].path for m in held), "; ".join(said(m) for m in held)),
            "expect": agrees(first), "expect_source": source, "estimator": "Session",
            "construct": {"record": False}, "fit": False, "calls": t.calls}


def read_listed(path):
    """{a path: why} of the functions a person has listed (module note)."""
    out = {}
    for number_, line in enumerate(path.read_text().split("\n") if path.is_file() else [], 1):
        if not line.strip() or line.startswith("#"):
            continue
        columns = line.split("\t")
        if len(columns) != 2 or not columns[1].strip() or columns[0] in out:
            raise SystemExit("gen_gradient_checks: %s:%d: a row is a path and why, a tab between, once" % (LISTED, number_))
        out[columns[0]] = columns[1]
    return out


def made(lib, listed):
    """({a domain: [its tests]}, [(a path, what, why)] of the functions with a rule and without a test)."""
    paths = sorted((p for p in lib.functions if p in lib.ruled and R.public(lib, p) and not p[0].isupper()), key=lambda p: p.encode())

    def one(path):
        if path in listed:
            return Untested("listed", listed[path])
        try:
            return checked(lib, path)
        except Untested as why:
            return why
    left, by_domain, found = [], {}, {}
    second, second_by_domain, grad_by_domain = {}, {}, {}
    for path, x in zip(paths, fork_map.fork_map(one, paths)):
        if isinstance(x, Untested):
            left.append((path, x.what, x.why))
        else:
            found[path] = x
            by_domain.setdefault(views.domain(path), []).append(x[0])
            # the second-order tests of a function whose rule has a rule (module note, SECOND ORDER)
            again = second_of(x, set(rule_readers.twice_arguments(path)))
            if again is not None:
                second[path] = again
                if LISTED_SECOND + path not in listed:
                    second_by_domain.setdefault(views.domain(path), []).append(again[0])
                if LISTED_GRAD + path not in listed and grad_size(again) <= GRAD_MOST and not varies(lib, again[0]):
                    grad_by_domain.setdefault(views.domain(path), []).append(again[0])
    # the classes: a test a class, a check each of its methods and fitted attributes that have a rule
    classes = sorted((e for e in lib.classes.values() if not e.get("constructs")
                      and R.public(lib, gen_catalog.Source.class_path(e, e.get("py_def") or e["name"]))), key=lambda e: e["name"].encode())
    of_classes, known = {}, set(paths)
    for e, (members, lost) in zip(classes, fork_map.fork_map(lambda e: class_checks(lib, e, listed), classes)):
        left += lost
        known.update(m.path for m in members)
        known.update(row[0] for row in lost)
        if members:
            path = gen_catalog.Source.class_path(e, e.get("py_def") or e["name"])
            of_classes.setdefault(views.domain(path), []).append((path, members))
    # (a row "second:<path>" takes a function's second-order test out: its path has to be one that would have one)
    known.update(word + p for p in second for word in (LISTED_SECOND, LISTED_GRAD))
    idle = sorted(p for p in listed if p not in known)
    if idle:
        raise SystemExit("gen_gradient_checks: %s: no function, method or attribute with a rule has these names: %s" % (
            LISTED, ", ".join(idle)))
    out = {}
    for domain in sorted(set(by_domain) | set(of_classes)):
        lanes = [gradient_lane(name, [found[c.path] for c in calls]) for name, calls in R.groups(by_domain.get(domain, []))]
        lanes += [gradient_lane(path, members) for path, members in of_classes.get(domain, [])]
        lanes += [gradient_lane(name, [second[c.path] for c in calls], MODE)
                  for name, calls in R.groups(second_by_domain.get(domain, []))]
        lanes += [gradient_lane(name, [second[c.path] for c in calls], GRAD)
                  for name, calls in R.groups(grad_by_domain.get(domain, []))]
        out[domain] = lanes
    left.sort(key=lambda row: row[0].encode())
    return out, left


def file_text(domain, lanes):
    """A file of verify tests: a line a member of a test, a line a call."""
    def text(value):
        return json.dumps(value, ensure_ascii=False)
    out = ["{\"source\": %s," % text("GENERATED by tools/ops/gen_gradient_checks.py from the default-settings cases of `%s`; do not edit. "
                                     "What the tests state and where the cases come from: its module note." % domain), " \"lanes\": ["]
    for k, x in enumerate(lanes):
        out += ["  {\"lane\": %s, \"profile\": %s," % (text(x["lane"]), text(x["profile"]))]
        out += ["   %s: %s," % (text(key), text(x[key])) for key in ("note", "expect", "expect_source")]
        out.append("   \"estimator\": %s, \"construct\": %s, \"fit\": %s," % tuple(map(text, (x["estimator"], x["construct"], x["fit"]))))
        calls = [("   \"calls\": [" if j == 0 else "             ") + text(c) for j, c in enumerate(x["calls"])]
        out.append(",\n".join(calls) + "]}" + ("," if k + 1 < len(lanes) else ""))
    return "\n".join(out) + "\n ]}\n"


def arm_rows(tests):
    """The row of ARMS: the test that holds the arm's function."""
    name, patch, path = ARM
    held = [x["lane"] for lanes in tests.values() for x in lanes
            if any(v.get("text") == path for c in x["calls"] for v in c.get("values") or [])]
    if not held:
        raise SystemExit("gen_gradient_checks: no test checks %s, whose rule the arm %s makes wrong: name another function in ARM and cut "
                         "its patch" % (path, name))
    return ["\t".join((name, patch, "capi", "cpu+gpu", "core:" + held[0], (
        "The rule of %s gives half its slope in x (the patch: src/autograd/function_rules_special.mojo SPECIAL_RULES, its row's "
        "derivative times 0.5): the reverse sweep is half the numerical derivative, agrees is 0 where the test states 1: REFUSED on "
        "both columns." % path)))]


def with_rows(text, rows):
    """The arm table's text with `rows` between its two marks, at its end where it has none."""
    block = "\n".join([MARKS[0], *rows, MARKS[1]]) + "\n"
    start, end = text.find(MARKS[0]), text.find(MARKS[1])
    if start < 0 or end < 0:
        return text + ("" if text.endswith("\n") else "\n") + block
    return text[:start] + block + text[end + len(MARKS[1]) + 1:]


def files_of(repo, tests):
    """{a file, relative to `repo`: its text}."""
    out = {"%s/%s%s.json" % (LANES, PREFIX, domain): file_text(domain, lanes) for domain, lanes in tests.items()}
    out[ARMS] = with_rows((repo / ARMS).read_text(encoding="utf-8"), arm_rows(tests))
    return out


def main(argv=None, repo=REPO):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    what = ap.add_mutually_exclusive_group()
    what.add_argument("--check", action="store_true", help="compare the files with what would be written; writes nothing")
    what.add_argument("--why", type=Path, metavar="FILE", help="write the functions with a rule and without a test, and why, into FILE")
    args = ap.parse_args(argv)
    repo = Path(repo)
    tests, left = made(R.Library(repo), read_listed(repo / LISTED))
    lanes = [x for held in tests.values() for x in held]
    checks = sum(1 for x in lanes for c in x["calls"] if c.get("function") == CHECK)
    why = {}
    for _, word, _ in left:
        why[word] = why.get(word, 0) + 1
    print("gen_gradient_checks: %d checks in %d tests of %d domains; with a rule and without a check: %s" % (
        checks, len(lanes), len(tests), ", ".join("%d %s" % (n, w) for w, n in sorted(why.items())) or "none"))
    if args.why:
        args.why.write_text("".join("\t".join(row) + "\n" for row in [("path", "what", "why")] + left))
        return 0
    files = files_of(repo, tests)
    stale = [p for p in sorted((repo / LANES).glob(PREFIX + "*.json")) if p.relative_to(repo).as_posix() not in files]
    if args.check:
        wrong = ["%s differs" % name for name, text in sorted(files.items())
                 if not (repo / name).is_file() or (repo / name).read_text(encoding="utf-8") != text]
        wrong += ["%s is no longer written" % p.relative_to(repo).as_posix() for p in stale]
        for line in wrong:
            print("GRADIENT %s" % line)
        return 1 if wrong else 0
    for name, text in files.items():
        (repo / name).write_text(text, encoding="utf-8")
    for p in stale:
        p.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
