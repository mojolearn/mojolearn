# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE STEP OF AN OPTIMIZER AS A FORMULA (lane w1250), answered by training/rule_rows_optim.mojo: the parameters step_functional answers, in
the parameters and the gradients it was given and in the settings the optimizer was made with as tensors ("SGD" {"@new": {"lr":
{"@value": 0}}}). The step's number and the buffers it found are the method's output `state_before` (training/optim_member.mojo
`_state_before`), and constant: a state that an earlier step on tensors of the graph left has no rule, and is refused.

With g the gradient (its negative with maximize), wd p added to it, or p first times 1 - lr wd where the decay is decoupled (AdamW, Lion,
Adafactor, and by their own setting Adam, NAdam, RAdam), and a^t the power of the step's number t:

  SGD       b' = mu b + (1 - damp) g (g at the first step);  p' = p - lr b', or - lr (g + mu b') with nesterov; - lr g without momentum
  Adam      m' = b1 m + (1 - b1) g;  v' = b2 v + (1 - b2) g^2 (amsgrad: the greater of it and the greatest before);
            p' = p - lr / (1 - b1^t) m' / (sqrt(v') / sqrt(1 - b2^t) + eps)
  RMSprop   v' = a v + (1 - a) g^2;  d = sqrt(v') + eps, centered sqrt(v' - ga'^2) + eps;  p' = p - lr g / d, or by mu b + g / d
  Adagrad   s' = s + g^2;  p' = p - lr / (1 + (t - 1) lr_decay) g / (sqrt(s') + eps)
  Lion      p' = p - lr sign(b1 m + (1 - b1) g): a step function of the gradients and of the betas, in which a gradient is refused
  Adamax    u' = max(b2 u, |g| + eps);  p' = p - lr / (1 - b1^t) m' / u'
  NAdam     mu_t = b1 (1 - 0.96^(t psi) / 2);  p' = p - lr ((1 - mu_t) / (1 - M') g + mu_t+1 / (1 - M' mu_t+1) m') / d
  RAdam     p' = p - A m' / (sqrt(v') + eps), or - lr / (1 - b1^t) m' before the variance is told (rho_t at most 5)
  Adadelta  v' = r v + (1 - r) g^2;  p' = p - lr sqrt(u + eps) / sqrt(v' + eps) g
  LAMB      u = m' / (1 - b1^t) / (sqrt(v') / sqrt(1 - b2^t) + eps) + wd p;  p' = p - lr |p| / |u| u, g first over max(1, |g| / most)
  Adafactor the gradient over the root of its factored second moment, by max(eps1, rms p) min(lr, 1 / sqrt t), clipped at rms d

THE CHECK is of the step itself, p' - p, to a hundredth: what p' - p keeps in float32. Where a root's argument is 0 the slope is 0.

CARE: once per node, output and set of shapes; the loops are over the parameters of the call. State: none. Unsafe memory operations:
none."""
from autograd.function_rule_kit import RuleCall
from autograd.function_rule_rows import wants_only
from autograd.function_rule_state import RuleStatement, stated_beside
from autograd.member_family import MEMBER_SETTING
from autograd.rule_text import rule_cut

#: float32's machine epsilon, Adafactor's first eps where it is None
comptime _MACHINE = 1.1920928955078125e-07
#: the settings that are real numbers, of every optimizer but Lion (`_served`): a tensor given for one carries its gradient
comptime REAL_SETTINGS: StaticString = "lr,momentum,dampening,weight_decay,betas,eps,alpha,lr_decay,initial_accumulator_value,rho,momentum_decay,beta2_decay,d,max_grad_norm"


#: step_functional's one list: the parameters, then a gradient for each
comptime _GIVEN: StaticString = "params_and_grads"


def _tensors(call: RuleCall) -> List[Int]:
    """The inputs of step_functional's list, in order."""
    var found = List[Int]()
    var key = String(_GIVEN)
    for k in range(len(call.array_keys)):  # small-loop(the call's arrays)
        if call.array_keys[k] == key:
            found.append(call.array_inputs[k])
    return found^


def _half(listed: List[Int], which: Int) -> List[Int]:
    """The parameters (`which` 0) or the gradients (1) of the list."""
    var count = len(listed) // 2
    var found = List[Int](capacity=count)
    for k in range(count):  # small-loop(the parameters)
        found.append(listed[which * count + k])
    return found^


def _gradient_asked(s: RuleStatement, count: Int) -> Bool:
    """A gradient is asked in one of the `count` gradients of the list, its second half."""
    var seen = 0
    var key = String(_GIVEN)
    for k in range(len(s.array_keys)):  # small-loop(the node's array arguments, once per binding)
        if s.array_keys[k] == key:
            if seen >= count and s.needs[k]:
                return True
            seen += 1
    return False


def _which(call: RuleCall, count: Int) -> Int:
    """The parameter the asked output is; -1 for the output `state_before`. The method has two outputs and the state: output 0 is `updated`, its
    part j number 3 (j + 1) (autograd/function_node.mojo `fn_outputs`, THE NUMBERS)."""
    if call.output == 0 and count == 1:
        return 0
    return call.output // 3 - 1 if call.output >= 3 and call.output % 3 == 0 and call.output // 3 <= count else -1


def _is(call: RuleCall, name: StaticString) -> Bool:
    return call.name.startswith(String(name) + ".")


def _factors(call: RuleCall, i: Int) -> Tuple[Int, Int]:
    """The floats of Adafactor's two factors of input i: every matrix's rows and columns; a vector's variance and none."""
    var shape = call.in_shapes[i].dims()
    var rank = len(shape)
    if rank < 2:
        return (max(call.in_shapes[i].count(), 1), 0)
    var stack = 1
    for k in range(rank - 2):  # small-loop(a tensor's axes)
        stack *= shape[k]
    return (max(stack * shape[rank - 2], 1), max(stack * shape[rank - 1], 1))


def steps_reads(call: RuleCall, mut names: List[String], mut dims: List[List[Int]]) raises -> Bool:
    """The output `state_before`; False: no rule for these arguments."""
    var listed = _tensors(call)
    var ps = _half(listed, 0)
    if len(ps) == 0 or len(listed) != 2 * len(ps) or _which(call, len(ps)) < 0:
        return False
    var words = 2
    for j in range(len(ps)):  # small-loop(the parameters)
        if _is(call, "Adafactor"):
            var both = _factors(call, ps[j])
            words += both[0] + both[1]
        else:
            words += 3 * call.in_shapes[ps[j]].count() + 1
    names.append(String("@output 1"))
    dims.append([words])
    return True


# ================================================================================================ the settings
def _setting(call: RuleCall, mut s: RuleStatement, name: String, default: Float64) raises -> Int:
    """A setting: its tensor, or its number."""
    var given = s.arg(String(MEMBER_SETTING) + name)
    return s.p.line(given) if given >= 0 else s.constant(call.real(name, default))


def _beta(call: RuleCall, mut s: RuleStatement, k: Int, default: Float64) raises -> Int:
    """betas[k]."""
    var given = s.arg(String(MEMBER_SETTING) + "betas")
    if given >= 0:
        return s.p.narrow(s.p.line(given), 0, k, 1)
    var at = call.at("betas")
    return s.constant(call.values[at].numbers[k] if at >= 0 and len(call.values[at].numbers) == 2 else default)


def _f(mut s: RuleStatement, text: String, names: String, args: List[Int]) raises -> Int:
    return s.formula(text, rule_cut(names, ord(",")), args)


def _power(mut s: RuleStatement, base: Int, t: Int) raises -> Int:
    """base^t, 0 at 0."""
    return _f(s, String("where(gt(b,0),exp(t*log(where(gt(b,0),b,1))),0)"), String("b,t"), [base, t])


def _root(mut s: RuleStatement, v: Int) raises -> Int:
    return _f(s, String("where(gt(v,0),sqrt(where(gt(v,0),v,1)),0)"), String("v"), [v])


def _moment(mut s: RuleStatement, beta: Int, before: Int, g: Int) raises -> Int:
    return _f(s, String("b*m+(1-b)*g"), String("b,m,g"), [beta, before, g])


def _square(mut s: RuleStatement, beta: Int, before: Int, g: Int) raises -> Int:
    return _f(s, String("b*v+(1-b)*g*g"), String("b,v,g"), [beta, before, g])


def _served(call: RuleCall) raises -> List[String]:
    """The arguments a step moves with smoothly: the parameters and the gradients, and the settings that are real numbers. Lion's step
    takes the sign of its average, a step function of the gradients (`_gradient_asked`) and of the betas."""
    var names: List[String] = [String(_GIVEN)]
    var settings = rule_cut(String("lr,weight_decay") if _is(call, "Lion") else String(REAL_SETTINGS), ord(","))
    for k in range(len(settings)):  # small-loop(the settings' names, once per binding)
        names.append(String(MEMBER_SETTING) + settings[k])
    return names^


# ================================================================================================ the step
def steps_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var listed = s.items(String(_GIVEN))
    var ps = _half(listed, 0)
    var gs = _half(listed, 1)
    var j = _which(call, len(ps))
    if not wants_only(s, _served(call)) or (_is(call, "Lion") and _gradient_asked(s, len(ps))):
        return -1
    var before = s.others[0]  # (the output state_before)
    var t = s.p.narrow(before, 0, 0, 1)
    var p = s.p.line(ps[j])
    var g = s.p.line(gs[j])
    if call.truth("maximize", False):
        g = s.p.scale(g, Float32(-1))
    var made: Int
    if _is(call, "Adafactor"):
        made = _adafactor(call, s, ps, p, g, j, t)
    else:
        # the three buffers of this parameter
        var total = 0
        var first = 0
        for i in range(len(ps)):  # small-loop(the parameters)
            if i == j:
                first = total
            total += s.p.shapes[ps[i]].count()
        var n = s.p.shapes[p].count()
        var buffers: List[Int] = [
            s.p.narrow(before, 0, 2 + first, n), s.p.narrow(before, 0, 2 + total + first, n),
            s.p.narrow(before, 0, 2 + 2 * total + first, n),
        ]
        if _is(call, "LAMB"):
            made = _lamb(call, s, gs, p, g, t, buffers)
        else:
            var started = s.p.narrow(before, 0, 2 + 3 * total + j, 1)
            made = _element(call, s, p, g, t, s.p.narrow(before, 0, 1, 1), started, buffers)
    # the check, of the step the parameters took
    var answer = s.p.line(s.answer)
    var off = _f(s, String("1-le(abs((a-p)-(b-p)),0.01*abs(b-p)+0.0000005*abs(p)+1e-12)"), String("a,b,p"),
                 [s.hold(made), answer, s.hold(p)])
    s.refuse(off, String("the formula does not give the optimizer's step in float32"))
    return stated_beside(s, made)  # (one parameter's step does not move with another's, nor with a setting its formula lacks)


def _decayed(mut s: RuleStatement, p: Int, lr: Int, wd: Int) raises -> Int:
    """The decoupled decay: p (1 - lr wd)."""
    return _f(s, String("p*(1-l*w)"), String("p,l,w"), [p, lr, wd])


def _element(call: RuleCall, mut s: RuleStatement, p_in: Int, g_in: Int, t: Int, product: Int, started: Int, buffers: List[Int]) raises -> Int:
    """The optimizers whose step is one formula an element (module note)."""
    var p = p_in
    var g = g_in
    var adam = _is(call, "Adam") or _is(call, "AdamW")
    var slow = 0.01 if _is(call, "RMSprop") or _is(call, "Adagrad") else (
        0.002 if _is(call, "Adamax") or _is(call, "NAdam") else (0.0001 if _is(call, "Lion") else (1.0 if _is(call, "Adadelta") else 0.001)))
    var lr = _setting(call, s, String("lr"), slow)
    var wd = _setting(call, s, String("weight_decay"), 0.01 if _is(call, "AdamW") else 0.0)
    if _is(call, "AdamW") or _is(call, "Lion") or call.truth("decoupled_weight_decay", False):
        p = _decayed(s, p, lr, wd)
    else:
        g = s.p.add(g, s.p.mul(wd, p))
    if _is(call, "SGD"):
        var mu = _setting(call, s, String("momentum"), 0.0)
        if s.arg(String(MEMBER_SETTING) + "momentum") < 0 and call.real("momentum", 0.0) == 0.0:
            return s.p.sub(p, s.p.mul(lr, g))
        var damp = _setting(call, s, String("dampening"), 0.0)
        var buffer = _f(s, String("where(i,m*b+(1-d)*g,g)"), String("i,m,b,d,g"), [started, mu, buffers[0], damp, g])
        var way = s.p.add(g, s.p.mul(mu, buffer)) if call.truth("nesterov", False) else buffer
        return s.p.sub(p, s.p.mul(lr, way))
    var eps = _setting(call, s, String("eps"), 1e-10 if _is(call, "Adagrad") else (1e-6 if _is(call, "Adadelta") else 1e-8))
    if _is(call, "RMSprop"):
        var alpha = _setting(call, s, String("alpha"), 0.99)
        var v = _square(s, alpha, buffers[1], g)
        if call.truth("centered", False):
            var middle = _moment(s, alpha, buffers[2], g)
            v = s.p.sub(v, s.p.mul(middle, middle))
        var move = s.p.div(g, s.p.add(_root(s, v), eps))
        var mu = _setting(call, s, String("momentum"), 0.0)
        return _f(s, String("p-l*(m*b+q)"), String("p,l,m,b,q"), [p, lr, mu, buffers[0], move])
    if _is(call, "Adagrad"):
        var held = buffers[1]
        var began = s.arg(String(MEMBER_SETTING) + "initial_accumulator_value")
        if began >= 0:  # (the sum begins with it, and no step before this one moved it with a tensor of the graph)
            held = s.along(held, s.p.line(began), s.p.full([1], Float32(1)))
        var total = s.p.add(held, s.p.mul(g, g))
        var decay = _setting(call, s, String("lr_decay"), 0.0)
        return _f(s, String("p-l/(1+(t-1)*c)*g/(r+e)"), String("p,l,t,c,g,r,e"), [p, lr, t, decay, g, _root(s, total), eps])
    if _is(call, "Adadelta"):
        var rho = _setting(call, s, String("rho"), 0.9)
        var v = _square(s, rho, buffers[1], g)
        return _f(s, String("p-l*sqrt(u+e)/sqrt(v+e)*g"), String("p,l,u,e,v,g"), [p, lr, buffers[0], eps, v, g])
    var first = _beta(call, s, 0, 0.9)
    var second = _beta(call, s, 1, 0.999)
    if _is(call, "Lion"):
        return s.p.sub(p, s.p.mul(lr, s.hold(s.p.sign(_moment(s, first, buffers[0], g)))))
    var m = _moment(s, first, buffers[0], g)
    var warm = _f(s, String("1-q"), String("q"), [_power(s, first, t)])
    if _is(call, "Adamax"):
        return _f(s, String("U=where(gt(b*u,abs(g)+e),b*u,abs(g)+e); p-l/c*m/U"), String("b,u,g,e,p,l,c,m"),
                  [second, buffers[1], g, eps, p, lr, warm, m])
    var v = _square(s, second, buffers[1], g)
    var spread = _f(s, String("1-q"), String("q"), [_power(s, second, t)])
    if adam:
        if call.truth("amsgrad", False):
            v = _f(s, String("where(gt(v,w),v,w)"), String("v,w"), [v, buffers[2]])
        return _f(s, String("p-l/c*m/(r/sqrt(d)+e)"), String("p,l,c,m,r,d,e"), [p, lr, warm, m, _root(s, v), spread, eps])
    if _is(call, "NAdam"):
        var psi = _setting(call, s, String("momentum_decay"), 0.004)
        var now = _f(s, String("b*(1-0.5*exp(t*k*log(0.96)))"), String("b,t,k"), [first, t, psi])
        var next = _f(s, String("b*(1-0.5*exp((t+1)*k*log(0.96)))"), String("b,t,k"), [first, t, psi])
        var gone = s.p.mul(product, now)
        var under = s.p.add(_f(s, String("r/sqrt(d)"), String("r,d"), [_root(s, v), spread]), eps)
        var way = _f(s, String("(1-u)/(1-q)*g+w/(1-q*w)*m"), String("u,q,g,w,m"), [now, gone, g, next, m])
        return _f(s, String("p-l*y/d"), String("p,l,y,d"), [p, lr, way, under])
    if not _is(call, "RAdam"):
        return -1
    var shape = _f(
        s, String("R=2/(1-b)-1; Q=R-2*t*(1-d)/d; H=where(gt(Q,5),Q,6); ")
        + "where(gt(Q,5),sqrt((H-4)*(H-2)*R/((R-4)*(R-2)*H))*sqrt(d),0)", String("b,t,d"), [second, t, spread])
    return _f(s, String("where(gt(a,0),p-l*a/c*m/(r+e),p-l/c*m)"), String("a,p,l,c,m,r,e"), [shape, p, lr, warm, m, _root(s, v), eps])


def _lamb(call: RuleCall, mut s: RuleStatement, gs: List[Int], p: Int, g_in: Int, t: Int, buffers: List[Int]) raises -> Int:
    var lr = _setting(call, s, String("lr"), 0.001)
    var wd = _setting(call, s, String("weight_decay"), 0.01)
    var eps = _setting(call, s, String("eps"), 1e-6)
    var first = _beta(call, s, 0, 0.9)
    var second = _beta(call, s, 1, 0.999)
    var g = g_in
    var clips = s.arg(String(MEMBER_SETTING) + "max_grad_norm") >= 0 or call.at("max_grad_norm") >= 0 or not call.named("max_grad_norm")
    if clips:
        var squares = List[Int]()
        for i in range(len(gs)):  # small-loop(the gradients)
            var one = s.p.line(gs[i])
            squares.append(s.p.sum(s.p.mul(one, one), [0]))
        var length = _root(s, s.p.sum(s.p.join(squares, 0), [0]))
        g = _f(s, String("g/where(gt(n,m),n/m,1)"), String("g,n,m"), [g, length, _setting(call, s, String("max_grad_norm"), 1.0)])
    var m = _moment(s, first, buffers[0], g) if call.truth("grad_averaging", True) else _f(
        s, String("b*m+g"), String("b,m,g"), [first, buffers[0], g])
    var v = _square(s, second, buffers[1], g)
    var one = s.constant(1.0)
    var warm = one
    var spread = one
    if call.truth("bias_correction", True):
        warm = s.p.sub(one, _power(s, first, t))
        spread = s.p.sub(one, _power(s, second, t))
    var way = _f(s, String("m/c/(r/sqrt(d)+e)+w*p"), String("m,c,r,d,e,w,p"), [m, warm, _root(s, v), spread, eps, wd, p])
    var decays = s.arg(String(MEMBER_SETTING) + "weight_decay") >= 0 or call.real("weight_decay", 0.01) != 0.0
    if decays or call.truth("always_adapt", False):
        var size = _root(s, s.p.sum(s.p.mul(p, p), [0]))
        var reach = _root(s, s.p.sum(s.p.mul(way, way), [0]))
        var trust = _f(s, String("where(gt(a,0)*gt(b,0),a/where(gt(b,0),b,1),1)"), String("a,b"), [size, reach])
        if call.truth("trust_clip", False):
            trust = _f(s, String("where(gt(r,1),1,r)"), String("r"), [trust])
        way = s.p.mul(way, trust)
    return s.p.sub(p, s.p.mul(lr, way))


def _adafactor(call: RuleCall, mut s: RuleStatement, ps: List[Int], p: Int, g: Int, j: Int, t: Int) raises -> Int:
    """PyTorch's Adafactor of one tensor (sequence/adafactor.mojo): of more than two axes, a stack of matrices."""
    var lr = _setting(call, s, String("lr"), 0.01)
    var wd = _setting(call, s, String("weight_decay"), 0.0)
    var decay = _setting(call, s, String("beta2_decay"), -0.8)
    var most = _setting(call, s, String("d"), 1.0)
    var least: Int
    var floor: Int
    var pair = s.arg(String(MEMBER_SETTING) + "eps")
    var at = call.at("eps")
    if pair >= 0:
        least = s.p.narrow(s.p.line(pair), 0, 0, 1)
        floor = s.p.narrow(s.p.line(pair), 0, 1, 1)
    elif at >= 0 and len(call.values[at].numbers) == 2:
        var given = call.values[at].numbers[0]
        least = s.constant(given if given == given else _MACHINE)  # (a None is no number)
        floor = s.constant(call.values[at].numbers[1])
    else:
        least = s.constant(_MACHINE)
        floor = s.constant(1e-3)
    var inputs = _tensors(call)  # (the parameters first)
    var first = 2
    for i in range(j):  # small-loop(the parameters before this one)
        var both = _factors(call, inputs[i])
        first += both[0] + both[1]
    var mine = _factors(call, inputs[j])
    var n = s.p.shapes[p].count()
    var by = _f(s, String("exp(k*log(t))"), String("k,t"), [decay, t])
    var tiny = s.p.mul(least, least)
    var way: Int
    if mine[1] == 0:
        var v = _f(s, String("v+(g*g-v)*w"), String("v,g,w"), [s.p.narrow(s.others[0], 0, first, n), g, by])
        way = _f(s, String("g/sqrt(where(gt(v,e),v,e))"), String("g,v,e"), [g, v, tiny])
    else:
        var shape = s.p.dims(ps[j])
        var columns = shape[len(shape) - 1]
        var rows = shape[len(shape) - 2]
        var stack = n // (rows * columns)
        var table = s.p.reshape(g, [stack, rows, columns])
        var squares = s.p.mul(table, table)
        var held_rows = s.p.reshape(s.p.narrow(s.others[0], 0, first, mine[0]), [stack, rows, 1])
        var held_columns = s.p.reshape(s.p.narrow(s.others[0], 0, first + mine[0], mine[1]), [stack, 1, columns])
        var row = _f(s, String("a+(b-a)*w"), String("a,b,w"), [held_rows, s.mean(squares, [2]), by])
        var column = _f(s, String("a+(b-a)*w"), String("a,b,w"), [held_columns, s.mean(squares, [1]), by])
        var middle = _f(s, String("where(gt(m,e),m,e)"), String("m,e"), [s.mean(row, [1]), least])
        var estimate = s.p.div(s.p.mul(row, column), middle)
        way = s.p.line(_f(s, String("g/sqrt(where(gt(v,e),v,e))"), String("g,v,e"), [table, estimate, tiny]))
    var share = s.constant(1.0 / Float64(max(n, 1)))
    var size = _root(s, s.p.mul(s.p.sum(s.p.mul(p, p), [0]), share))
    var reach = _root(s, s.p.mul(s.p.sum(s.p.mul(way, way), [0]), share))
    return _f(s, String("L=where(lt(l,1/sqrt(t)),l,1/sqrt(t)); Z=where(gt(z,f),z,f); R=where(gt(r/d,1),r/d,1); p*(1-l*w)-Z*L/R*u"),
              String("l,t,z,f,r,d,p,w,u"), [lr, t, size, floor, reach, most, p, wd, way])


# ================================================================================================ the scaler
def scaled_reads(call: RuleCall, mut names: List[String], mut dims: List[List[Int]]) raises -> Bool:
    """The scale (1 of a scaler that is not enabled)."""
    names.append(String("get_scale"))
    dims.append([1])
    return True


def scaled_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """GradScaler.scale: each array times the scale; output 0, or part k numbered k + 1."""
    var given = s.items(String("outputs"))
    var k = call.output if len(given) == 1 else call.output - 1
    if k < 0 or k >= len(given):
        return -1
    return stated_beside(s, s.p.mul(s.p.line(given[k]), s.others[0]))
