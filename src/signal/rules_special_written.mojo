# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DERIVATIVES OF THREE SPECIAL FUNCTIONS THAT NO EXPRESSION OF THEIR TABLE HOLDS, written with
autograd/function_rule_kit.mojo and answered by signal/rule_rows_special.mojo (beside the special functions since lane w1110b,
2026-12-30, unchanged): special.voigt_profile and special.zetac (lane w919, 2026-12-25) and special.sph_harm_y (lane w1097,
2026-12-29; docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T4). G is the gradient of the answer. And utils.extmath.softmax,
whose entry table is special's own (lane w1110c).

special.sph_harm_y, Y_n^m(theta, phi), complex: the answer is a tensor of pairs (re, im) and G the same. dY/dtheta and dY/dphi
are the function's own second output (diff_n=1): dtheta = Re G Re dY + Im G Im dY, summed over nothing: one element an
element. IN THE TWO ANGLES the function is smooth at the poles too, so no point is refused but one whose answer is not finite.
The limit: with P_n^m the function of theta alone, dP_n^m/dtheta = (L(m) P_n^(m+1) - L(m-1) P_n^(m-1)) / 2, L(m) = sqrt((n - m)
(n + m + 1)) (core/special_legendre_d64.mojo `sphere_slope`: no division by sin theta), and at theta = 0 and pi every order
but 0 is 0; so dY/dtheta is -+ sqrt(n (n + 1)) P_n^0 e^(i m phi) / 2 at m = +-1 and 0 at every other order, and dY/dphi = i m Y
is 0. The degree and the order are whole numbers and have none. The spherical harmonic TRANSFORMS are estimators:
x_fft/rules_spheres.mojo.

CARE: built once per binding. A backward calls sph_harm_y once, or fft.rfft and special.wofz once. State: none. Unsafe memory
operations: none."""
from autograd.function_rule_kit import RuleCall, RuleBuild, rule_mark, RULE_LT
from core.native_json_value import json_float_text
from autograd.function_rule_calls import rule_reads_all
from autograd.function_rule_state import stated_number
from autograd.function_rule_steps import _counting, _formula, _spread
from autograd.function_rules_expr import ROW_LINE_MOST
from autograd.rule_op_words import OPS_ROW_ADJOINT, ROW_ADJOINT_SOFTMAX

#: the rules' numbers (of lane w919's range 8968 .. 8989)
comptime FN_RULE_HARMONIC = 8969  # special.sph_harm_y
comptime FN_RULE_VOIGT = 8972
comptime FN_RULE_ZETAC = 8989
comptime FN_RULE_SOFTMAX = 8990  # utils.extmath.softmax, whose table is special's (mojolearn.special.lse.v1)


def fn_special_written_find(name: String) -> Int:
    """The rule of the function `name`, -1 for a function without one here. Once per function node per session."""
    if name == "utils.extmath.softmax":
        return FN_RULE_SOFTMAX
    if name == "special.voigt_profile":
        return FN_RULE_VOIGT
    if name == "special.zetac":
        return FN_RULE_ZETAC
    if name == "special.sph_harm_y" or name == "special.sph_harm_y_all":
        return FN_RULE_HARMONIC
    return -1


def fn_special_written_words(name: String) -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if name == "special.voigt_profile":
        return String(". Its rule serves x, sigma and gamma")
    if name == "special.sph_harm_y":
        return String(". Its rule serves the first output, in theta and phi")
    if name == "special.sph_harm_y_all":
        return String(". Its rule serves the first output: gradients with respect to theta, phi")
    if name == "utils.extmath.softmax":
        return String(". Its rule serves a dense real matrix")
    return String("")


def fn_special_written_rule(rule: Int, call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """The programs of `rule` for this node into `r`; False: no rule for these arguments (module note)."""
    if not rule_reads_all(call):
        return False
    if rule == FN_RULE_VOIGT:
        return _voigt(call, r)
    if rule == FN_RULE_HARMONIC:
        return _harmonic_table(call, r) if call.name == "special.sph_harm_y_all" else _harmonic(call, r)
    if rule == FN_RULE_SOFTMAX:
        return _softmax(call, r)
    return False if call.complex else _zetac(call, r)


# ================================================================================================ utils.extmath.softmax
def _softmax(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """The softmax of each row: g y - y <g, y>, by the kernel of the session's own softmax where a row is no longer than it
    takes (autograd/function_rules_expr.mojo ROW_LINE_MOST). Of lane w919; from autograd/function_rules_maps.mojo, unchanged."""
    if len(call.array_keys) != 1 or call.in_ids[0]:
        return False
    var dims = call.in_shapes[0].dims()
    if len(dims) != 2:
        return False
    var y = r.keep_answer()
    var g = r.gradient()
    if dims[1] <= ROW_LINE_MOST:
        var shape = r.backward.shapes[g]
        r.give(0, r.backward.node(OPS_ROW_ADJOINT, [y, g], [ROW_ADJOINT_SOFTMAX, 1], List[Float32](), shape))
        return True
    var weighed = r.backward.mul(g, y)
    var pulled = r.backward.mul(y, r.backward.sum(weighed, [1]))
    r.give(0, r.backward.sub(weighed, pulled))
    return True


# ================================================================================================ spherical harmonics
def _harmonic(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """special.sph_harm_y (module note): its first output, in theta and phi."""
    var it = call.array("theta")
    var ip = call.array("phi")
    var n = call.array("n")
    var m = call.array("m")
    if (call.output != 0 or not call.complex or it < 0 or ip < 0 or n < 0 or m < 0 or r.wants(n) or r.wants(m)
            or len(call.array_keys) != 4):
        return False
    r.refuse_answer(False, String("the answer is not finite"))
    var degree = r.keep_input(n)
    var order = r.keep_input(m)
    var theta = r.keep_input(it)
    var phi = r.keep_input(ip)
    var g = r.gradient()
    ref p = r.backward
    var dims = call.out_shape.dims()
    _ = dims.pop()
    var items = call.out_shape.count() // 2
    var pairs = dims.copy()
    pairs.append(2)
    pairs.append(2)
    var members = rule_mark(String("n"), 0) + ", " + rule_mark(String("m"), 1) + ", " + rule_mark(String("theta"), 2) + ", "
    members += rule_mark(String("phi"), 3) + ", \"diff_n\": 1"
    var called = p.call(call.name, [degree, order, theta, phi], members, call.out_shape.dims())
    var slopes = p.reshape(p.output(called, 1, pairs), [items, 2, 2])
    var product = p.sum(p.mul(slopes, p.reshape(g, [items, 1, 2])), [2])
    if r.wants(it):
        r.give(it, p.reshape(p.narrow(product, 1, 0, 1), dims))
    if r.wants(ip):
        r.give(ip, p.reshape(p.narrow(product, 1, 1, 1), dims))
    return True


def _harmonic_table(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """special.sph_harm_y_all: every degree 0 .. n and order -m .. m along two axes before the angles' (lane w1247). The slopes are
    its own second output (diff_n=1), as sph_harm_y's; an angle's gradient is summed over both axes with it."""
    var it = call.array("theta")
    var ip = call.array("phi")
    if call.output != 0 or not call.complex or (it < 0 and ip < 0) or r.wants(call.array("n")) or r.wants(call.array("m")):
        return False
    var degree = 0.0
    var order = 0.0
    if not stated_number(call, String("n"), degree) or not stated_number(call, String("m"), order):
        return False
    r.refuse_answer(False, String("the answer is not finite"))
    var members = String("\"n\": {\"@array\": ") + String(Int(degree)) + "}, \"m\": {\"@array\": " + String(Int(order)) + "}"
    var args = List[Int]()
    var names: List[String] = [String("theta"), String("phi")]
    var inputs: List[Int] = [it, ip]
    for k in range(2):  # small-loop(the two angles: a tensor, or a number of the call)
        if inputs[k] >= 0:
            members += ", " + rule_mark(names[k], len(args))
            args.append(r.keep_input(inputs[k]))
            continue
        var angle = 0.0
        if not stated_number(call, names[k], angle):
            return False
        members += String(", \"") + names[k] + "\": {\"@array\": " + json_float_text(angle) + "}"
    var g = r.gradient()
    ref p = r.backward
    var dims = call.out_shape.dims()
    _ = dims.pop()
    var items = call.out_shape.count() // 2
    var pairs = dims.copy()
    pairs.append(2)
    pairs.append(2)
    var called = p.call(call.name, args, members + ", \"diff_n\": 1", call.out_shape.dims())
    var slopes = p.reshape(p.output(called, 1, pairs), [items, 2, 2])
    var product = p.sum(p.mul(slopes, p.reshape(g, [items, 1, 2])), [2])
    for k in range(2):  # small-loop(as above)
        if r.wants(inputs[k]):
            r.give(inputs[k], p.reshape(p.narrow(product, 1, k, 1), dims))
    return True


# ================================================================================================ Voigt's profile
def _voigt(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """V = Re w(z) / (sigma sqrt(2 pi)), z = (x + i gamma) / (sigma sqrt 2), w' = -2 z w + 2 i / sqrt(pi):
        dV/dx = Re w' / (2 sqrt(pi) sigma^2),  dV/dgamma = -Im w' / (2 sqrt(pi) sigma^2),
        dV/dsigma = sigma d2V/dx2 = Re w'' / (2 sqrt(2 pi) sigma^2),  w'' = -2 w - 2 z w'.
    w is special.wofz of a complex argument, which the session has no value for: rfft of (x, -gamma, 0, 0) / (sigma sqrt 2)
    holds z at frequency 1 (x - gamma, x + i gamma, x + gamma), and wofz reads the transform's own complex field.
    The terms of w' and w'' cancel as |z| grows (|z|^4 units of the last place of w''; 4e-5 of it at |z| = 4.5), so from |z| =
    1.5 on they are taken from the integral w = (i / pi) I, I = integral exp(-t^2) / (z - t) dt, by the trapezoidal rule with
    step h = 3/4 at t = (n + a) h, whose derivatives have nothing to cancel: with r = x + i gamma and S = sigma sqrt 2,
        dV/dx - i dV/dgamma = -i h pi^(-3/2) sum exp(-t^2) / (r - S t)^2,
        dV/dsigma = Re(2 i sigma h pi^(-3/2) sum exp(-t^2) / (r - S t)^3),
    the Cauchy law's at sigma = 0. The rule's error is exp(-pi^2 / h^2) = 2e-8 once the pole at t = z is accounted for: for
    Im z < pi / h, w has the further term C = 2 exp(-z^2) / (1 - exp(-2 pi i (z / h - a))) (the residue of the kernel whose
    poles are the nodes). a is 0, or 1/2 where Re z lies within h / 4 of a node, so that neither part is large. At gamma = 0 C
    holds the whole real part, and the normal density's own derivatives are taken."""
    var ix = call.array("x")
    var js = call.array("sigma")
    var jg = call.array("gamma")
    if len(call.array_keys) != 3 or ix < 0 or js < 0 or jg < 0:
        return False
    # both widths 0 at x = 0 is a unit mass; a negative width has no law
    var flag = r.guard.sum(r.bad_answer(False), [0])
    for e in range(2):  # small-loop(the two widths)
        var i = js if e == 0 else jg
        var width = r.guard.line(r.guard.values(i, call.in_ids[i]))
        var below = r.guard.compare(RULE_LT, width, r.guard.number(width, Float32(0)))
        flag = r.guard.add(flag, r.guard.sum(below, [0]))
    r.refuse_if(flag, String("the profile is a point mass there, or a width is negative"))
    var x = r.keep_input(ix)
    var s = r.keep_input(js)
    var c = r.keep_input(jg)
    var y = r.keep_answer()
    var g = r.gradient()
    ref p = r.backward
    var dims = call.out_shape.dims()
    var m = call.out_shape.count()
    var column: List[Int] = [m, 1]
    x = p.reshape(_spread(p, p.values(x, call.in_ids[ix]), dims), column)
    s = p.reshape(_spread(p, p.values(s, call.in_ids[js]), dims), column)
    c = p.reshape(_spread(p, p.values(c, call.in_ids[jg]), dims), column)
    # N: |z| < 1.5. z's parts, 0 elsewhere (so that nothing infinite is transformed)
    var names: List[String] = [String("x"), String("s"), String("c"), String("G"), String("R")]
    var values: List[Int] = [x, s, c, p.reshape(g, column), p.reshape(y, column)]
    var near = String("S=1.4142135623730951*s;N=lt(x*x+c*c,4.5*s*s);")
    var parts = _formula(p, near + "D=where(N,S,1);where(N,x/D,0)&where(N,-c/D,0)", names, values, List[String]())
    var transformed = p.call(String("fft.rfft"), [p.join([parts[0], parts[1]], 1)],
                             String("\"x\": {\"@input\": 0}, \"n\": 4"), [m, 3, 2])
    var faddeeva = p.call(String("special.wofz"), [transformed], String("\"z\": {\"@input\": 0}"), [m, 3, 2])
    var here = p.narrow(faddeeva, 1, 1, 1)
    # Q: the pole counts. f: where z / h stands between two whole numbers, H the nodes' shift a, 0 or 1/2
    var pole = near + "Q=where(N,0,gt(s,0)*lt(c,4.1887902047863905*S)*lt(x*x,100*S*S));D=where(Q,S,1);a=where(Q,x/D,0);"
    pole += "f=a/0.75-floor(a/0.75);H=where(ge(f,0.25)*le(f,0.75),0,0.5);"
    # the sums over the nodes: i + i j = 1 / (r - S t), its square and its cube
    names.append(String("n"))
    values.append(p.reshape(p.sub(_counting(p, 12), p.full([12], Float32(6))), [1, 12]))
    var terms = _formula(p, pole + "t=0.75*(n+H);l=exp(-t*t);X=x-S*t;M=where(N,1,X*X+c*c);i=X/M;j=-c/M;"
                         + "k=i*i-j*j;o=2*i*j;l*k&l*o&l*(k*j+o*i)", names, values, List[String]())
    var sums: List[String] = [String("A"), String("B"), String("C")]
    for e in range(3):  # small-loop(the three sums)
        names.append(sums[e].copy())
        values.append(p.sum(terms[e], [1]))
    names.append(String("U"))
    values.append(p.reshape(p.narrow(here, 2, 0, 1), column))
    names.append(String("V"))
    values.append(p.reshape(p.narrow(here, 2, 1, 1), column))
    # C = 2 exp(-z^2) K, K = u + i v = 1 / (1 - T (cos y - i sin y)); K' = - i w (K^2 - K), K'' = - w^2 (2 K - 1)(K^2 - K),
    # w = 2 pi / h, K^2 - K = p + i q; C' = 2 exp(-z^2) (K' - 2 z K) = 2 exp(-z^2) (d1 + i e1),
    # C'' = 2 exp(-z^2) (K'' - 4 z K' + (4 z^2 - 2) K) = 2 exp(-z^2) (d2 + i e2)
    var text = pole + "b=where(Q,c/D,0);T=exp(8.377580409572781*b);y=6.283185307179586*(f-H);g=1-T*cos(y);h=T*sin(y);"
    text += "O=g*g+h*h;u=g/O;v=-h/O;p=u*u-v*v-u;q=2*u*v-v;d0=8.377580409572781*q;e0=-8.377580409572781*p;"
    text += "d1=d0-2*(a*u-b*v);e1=e0-2*(a*v+b*u);z1=4*(a*a-b*b)-2;z2=8*a*b;"
    text += "d2=-70.18385351885712*((2*u-1)*p-2*v*q)-4*(a*d0-b*e0)+z1*u-z2*v;"
    text += "e2=-70.18385351885712*((2*u-1)*q+2*v*p)-4*(a*e0+b*d0)+z1*v+z2*u;"
    text += "L=exp(b*b-a*a)/(D*D);P=L*cos(2*a*b);Y=L*sin(2*a*b);"
    # near: a + i b = z; w = U + i V; w' = E + i F; Re w'' = -2 U - 2 (a E - b F)
    text += "I=where(N,S,1);aa=x/I;bb=c/I;E=-2*(aa*U-bb*V);F=1.1283791670955126-2*(aa*V+bb*U);"
    text += "J=0.5641895835477563/(I*I);K=0.3989422804014327/(I*I);"
    text += "Z=eq(c,0)*gt(s,0);W=where(Z,s,1);"
    # lane w1453 (lane w1446's T3 a; audit w1430): THE SECOND DERIVATIVE MIXED WITH gamma AT gamma = 0. The two normal-law
    # slopes of Z hold ON gamma = 0 alone: their derivative in gamma (through R, the answer, a tensor of the graph in a
    # second-order walk) is -x / sigma^2 dV/dgamma and (x^2 / sigma^2 - 1) / sigma dV/dgamma, not the profile's. Each takes
    # c times what is missing, 0 at gamma = 0 (the first derivative is the normal law's, as it was) and with the slope in c
    # that makes the whole slope the profile's. By hand, V = Re F(x + i gamma), F(v) = w(v / S) / (sigma sqrt(2 pi)), and on
    # the real line w(t) = exp(-t^2) + 2 i D(t) / sqrt(pi), D Dawson's integral, t = x / S:
    #   dV/dgamma = -Im F' = -D1 / (pi sigma^2),             D1 = D'  = 1 - 2 t D
    #   d2V/dx dgamma = -Im F'' = -D2 / (sqrt(2) pi sigma^3), D2 = D'' = -2 D - 2 t D1
    #   d2V/dsigma dgamma = -sigma Im F''' = -D3 / (2 pi sigma^3),  D3 = D''' = -4 D1 - 2 t D2   (dV/dsigma = sigma d2V/dx2)
    #   kx = d2V/dx dgamma + (x / sigma^2) dV/dgamma = -(D2 / (sqrt(2) pi) + sqrt(2) t D1 / pi) / sigma^3
    #   ks = d2V/dsigma dgamma - (x^2 / sigma^2 - 1) / sigma dV/dgamma = (-D3 / (2 pi) + (2 t^2 - 1) D1 / pi) / sigma^3
    # D1, D2 and D3 cancel as t grows (1 - 2 t D is -1 / (2 t^2)): from t^2 = 25 on they are their own series in u = 1 / t^2,
    # D1 = -(u/2 + 3 u^2/4 + 15 u^3/8 + 105 u^4/16 + 945 u^5/32) and its two derivatives in t, good to 3e-5 of each there.
    # sigma below 1e-12 is read as 1e-12 in the two terms alone, so that sigma^3 is a float32 and 0 times it is 0. The
    # second derivatives in x and in sigma alone, and every one in gamma's own gradient, are untouched.
    text += "wc=where(gt(W,0.000000000001),W,0.000000000001);tt=x/(1.4142135623730951*W);dd=dawsn(tt);"
    text += "far=ge(tt*tt,25);tq=where(far,tt,5);uu=1/(tq*tq);"
    text += "m1=where(far,-uu*(0.5+uu*(0.75+uu*(1.875+uu*(6.5625+uu*29.53125)))),1-2*tt*dd);"
    text += "m2=where(far,uu*(1+uu*(3+uu*(11.25+uu*(52.5+uu*295.3125))))/tq,-2*dd-2*tt*m1);"
    text += "m3=where(far,-uu*uu*(3+uu*(15+uu*(78.75+uu*(472.5+uu*3248.4375)))),-4*m1-2*tt*m2);"
    text += "kx=-(0.22507907903927651*m2+0.45015815807855303*tt*m1)/(wc*wc*wc);"
    text += "ks=(-0.15915494309189535*m3+0.3183098861837907*(2*tt*tt-1)*m1)/(wc*wc*wc);"
    # h / pi^(3/2) = 0.13469034159387492; 2 / sqrt(pi) and 2 / sqrt(2 pi) before C' and C''
    text += "G*where(Z,-x*R/(W*W)+c*kx,where(N,J*E,0.13469034159387492*B+where(Q,1.1283791670955126*(d1*P+e1*Y),0)))&"
    text += "G*where(Z,R*(x*x/(W*W)-1)/W+c*ks,where(N,K*(-2*U-2*(aa*E-bb*F)),"
    text += "-0.26938068318774984*s*C+where(Q,0.7978845608028654*(d2*P+e2*Y),0)))&"
    text += "G*where(N,-J*F,0.13469034159387492*A-where(Q,1.1283791670955126*(e1*P-d1*Y),0))"
    var made = _formula(p, text, names, values, List[String]())
    r.give(ix, p.reshape(made[0], dims))
    r.give(js, p.reshape(made[1], dims))
    r.give(jg, p.reshape(made[2], dims))
    return True


# ================================================================================================ the zeta function
def _zetac(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """zeta'(s). The library answers zeta and not its derivative, so it is differentiated here from the Euler-Maclaurin sum
    of zeta (DLMF 25.2.9 with N = 8 and three Bernoulli terms, good to float32 for s >= 0); for s < 0 from the functional
    equation zeta(s) = A sin(pi s / 2) zeta(v), v = 1 - s, A = 2 (2 pi)^-v Gamma(v), the sine of s less a multiple of 4."""
    if len(call.array_keys) != 1 or call.array("x") < 0:
        return False
    r.refuse_answer(False, String("zeta has a pole at 1, or the answer is not finite"))
    var s = r.keep_input(0)
    var g = r.gradient()
    ref p = r.backward
    s = p.values(s, call.in_ids[0])
    var v = _formula(p, String("where(lt(s,0),1-s,s)"), [String("s")], [s], List[String]())[0]
    var text = String("T=exp(-2.0794415416798357*v);")
    var logs: List[String] = [String("0.6931471805599453"), String("1.0986122886681098"), String("1.3862943611198906"),
                              String("1.6094379124341003"), String("1.791759469228055"), String("1.9459101490553132")]
    var terms = String("1")
    for k in range(6):  # small-loop(the logarithms of 2 .. 7)
        terms += "+exp(-" + logs[k] + "*v)"
    text += terms + "+0.5*T+8*T/(v-1)+T*v*(0.010416666666666666+(v+1)*(v+2)*(-0.0000027126736111111"
    text += "+(v+3)*(v+4)*0.00000000100917810346))"
    var value = _formula(p, text, [String("v")], [v], List[String]())[0]
    var slope = _formula(p, text, [String("v")], [v], [String("v")])[0]
    var whole = String("r=s-4*floor(0.25*s);A=2*exp(lgamma(v)-1.8378770664093453*v);S=sin(1.5707963267948966*r);")
    whole += "G*where(lt(s,0),A*(S*((1.8378770664093453-digamma(v))*z-q)+1.5707963267948966*cos(1.5707963267948966*r)*z),q)"
    var made = _formula(p, whole, [String("s"), String("v"), String("z"), String("q"), String("G")], [s, v, value, slope, g],
                        List[String]())
    r.give(0, made[0])
    return True
