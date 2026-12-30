# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DERIVATIVES OF A CONTINUOUS DISTRIBUTION'S QUANTILES AND SUMMARIES (lane w915, 2026-12-25; docs/plans/
SCIENTIFIC_COMPOSITION.md part (d) T4; task R1 of lane w904): one rule for ppf and isf and one for mean, var, std and entropy of
every law of metricsfn/rules_laws_table.mojo LAW_RULES. Both are graphs of autograd/function_rules_expr.mojo.

THE QUANTILES. R = loc + scale X is the node's answer, X = (R - loc) / scale the standard law's quantile, f its density:

  d/dq      scale / f(X) for ppf, minus it for isf, f the law's own pdf (one-sided at q = 0 and 1). Where the density is 0 it is
            +inf or -inf, where it is infinite 0
  d/dloc    1
  d/dscale  (R - loc) / scale, which is X; for levy_stable at alpha = 1 in S1, whose variable is moved by 2 beta scale log(scale) /
            pi too, it is X + 2 beta log(scale) / pi, and 2 beta / pi is added (`_stable_turn`, the term of the cdf's rule)
  d/dshape  scale dX/dshape, dX/dshape = -(dF/dshape) / f(X) at a held X: minus the ratio LAW_RULES' fourth column gives, for
            the shapes that column serves. isf has the same: both tails move together

NO QUANTILE IS SOLVED AGAIN (lane w915a): X is read from the answer, so it has the answer's own float32 rounding: where loc is
large beside scale X, the gradient is the one at the X that R still holds, 6e-8 |R| / scale from the law's own.
X IS HELD INSIDE THE SUPPORT (`_held_inside`). That rounding may put X past an end, where the density reads 0 and the slope an
infinity for a finite one (uniform.ppf(1, 0.1, 0.2) reads X = 1.0000001). So at q = 0 and 1 X is the law's own `support`, and
between them at least one rounding inside it. A law on the whole line (LINE_LAWS) needs neither, nor does an answer without loc
and scale but where an end is a number float32 rounds (1 / c, 2 pi).

THE ENDS (QUANTILE_RULES). At q = 0 and 1 X is an end of the support. Where the end is finite its derivative in a shape is a
law's own: 0, or the third (lower end) or fourth (upper end) column here. Where it is infinite no derivative in a shape
exists, and the backward is refused in words before any gradient is written, as it is wherever such a derivative is not a
number (a q outside [0, 1], a shape outside its domain). An infinite quantile's own derivatives in q and scale are infinite.
The second column is dX/dshape itself where the ratio is 0 / 0 at an X that float32 rounds onto an end. The fifth and sixth
are dX/dq itself at the lower and the upper end, where the end is a number float32 rounds past, so that no density can be read
there: from X(q) of each law, kappa4's T^(k - 1) q^(h - 1), T = (1 - q^h) / h, tukeylambda's q^(lam - 1) + (1 - q)^(lam - 1),
genpareto's (1 - q)^(-c - 1), genextreme's (-log q)^(c - 1) / q, genhalflogistic's 2 ((1 - q) / (1 + q))^(c - 1) / (1 + q)^2, and
1 / f at pi of vonmises_line and at 2 pi of wrapcauchy.

THE SUMMARIES (SUMMARY_RULES). With m, v and h the standard law's mean, variance and entropy:

  mean     loc + scale m       d/dloc = 1   d/dscale = m           d/dshape = scale m'
  var      scale^2 v           0            2 var / scale          scale^2 v'
  std      scale sqrt(v)       0            std / scale            scale v' / (2 sqrt(v))
  entropy  h + log(scale)      0            1 / scale              h'

  law | m' | v' | h'      a derivative a shape, parted by &, after the parts they share (`T=1/c;`); "-": none

  the names a row may use  the shapes, and the law's own summaries of them: M, V and H (m, v, h), C3 and C4 (the third and
                           fourth moments about M: the law's `moment` at loc = -M), O (1 where levy_stable is in S0, else 0)
  ~expression              the derivative of the expression in that shape (`rule_diff`)
A gradient in a shape is refused in words where the summary itself is infinite or not a number.

WHERE A SHAPE IS REFUSED ("-", or a law with shapes and no line). The summary is an integral with no closed derivative in
the library's functions, or never a finite number, or the shape is a whole number:
  no line        alpha (mean and var infinite, the entropy an integral), genexpon, johnsonsb, powernorm (integrals), irwinhall,
                 ksone, kstwo (n a whole number)
  the mean and variance      exponpow, exponweib, powerlognorm, truncweibull_min's c; kappa4 (Beta functions of h and k that are
                 0 / 0 at h = 0 and at k = 0, which the library integrates); foldcauchy and skewcauchy have none
  the variance   vonmises (a series of Bessel functions of every order), levy_stable (finite at alpha = 2 alone)
  the entropy    argus, dpareto_lognorm but in u, exponnorm, exponweib in a, fatiguelife, foldnorm,
                 gausshyper, genhyperbolic, geninvgauss, johnsonsu, levy_stable, ncf, nct, ncx2, norminvgauss, powerlognorm in c,
                 rice, skewnorm, studentized_range, truncweibull_min in c, tukeylambda: the mean of a logarithm that no closed
                 function gives
  a shape        gausshyper a, b, c (parameters of 2F1), genhyperbolic and geninvgauss p (the order of a Bessel function),
                 studentized_range k (the range of k normals)
loc and scale are served for every law.

HOW THE LESS OBVIOUS ROWS ARE DERIVED (the constants and series: ~/mojolearn-evidence/w915/constants.tsv).
  argus          the score in chi is chi x^2 + a constant, so m' = chi Cov(x, x^2) and v' = chi Cov((x - m)^2, x^2)
  the truncated laws (loguniform, truncexpon, truncnorm, truncpareto, truncweibull_min) at an end e of density f: with the
                 sign - for a lower end, +- f (e - m), +- f ((e - m)^2 - v) and +- f (1 - h - log f)
  burr, burr12, fisk, gengamma, halfgennorm, invweibull, kappa3, mielke, weibull   m = E x and E x^2 are products of Gamma
                 functions; v' = v B + m^2 (B - 2 A), A and B the logarithmic derivatives of E x and E x^2
  chi, nakagami, nct, studentized_range, t   psi(h + 1/2) - psi(h) by its series in 1 / h from h = 4 (nct from df = 8)
  genextreme, tukeylambda    near 0 through L(c) = log Gamma(1 + 2 c) - 2 log Gamma(1 + c) = c^2 (zeta(2) - 2 zeta(3) c + ..)
  genhalflogistic            m = (2 - c (psi((c + 1) / 2) - psi(c / 2))) / c, v = 2 (m(c) - m(2 c)) / c - m(c)^2
  genhyperbolic  a normal mean and variance mixture: the cumulants of its mixing law, by K_(p+1), K_(p+2), K_(p+3)
  gompertz       m = e^c E_1(c), m' = m - 1 / c, and from E x^2 = 2 int x S(x) dx, v' = v - m^2
  truncpareto    E x^k is I(b - k) / I(b), I(s) the integral of e^(-s y) over y in [0, Z], Z = log c, whose logarithm falls in s
                 at Z times A(s), the mean of u in [0, 1] under e^(-s Z u): m' = m Z (A(b) - A(b - 1)), v' = Z (v (A(b) - A(b - 2)) +
                 m^2 (2 A(b - 1) - A(b - 2) - A(b))); near c = 1 through A(s) = 1/2 - t / 12 + t^3 / 720 - t^5 / 30240 + t^7 /
                 1209600 - t^9 / 47900160, t = s Z, whose differences are polynomials of b - 1
  exponpow, exponweib        h = h(1) - log c - (1 - 1 / c) L, L from the law's entropies at 1 and 2
  kappa4         log f = (1 - k) log T + (1 - h) log F, the mean of log F is -1 and that of log T is h's part of the entropy
  powerlognorm   log x is s times powernorm's variable: h' = 1 / s + powernorm's mean
  recipinvgauss, invgauss    e^z E_1(z) at z = 2 / mu, gompertz's mean

CARE: everything here runs once per node, output and set of shapes, when its backward is bound. The backward solves no quantile
and takes no mean, variance or entropy that the node's answer holds: it reads the answer (lane w915a; M of a variance, a
deviation or an entropy, and V of a mean or an entropy, are other summaries, called where a row reads them). Its peak memory is
a few tensors of the answer's shape. An ordinary call, and a node without a gradient, pay nothing.
THE GUARD of a gradient in a shape is computed once, when the node is recorded. An infinite end, a q outside [0, 1] and an
infinite value are read from q and the answer alone. The rest is the derivative itself, evaluated: whether a row's float32
operations meet 0 / 0 or inf - inf depends on X and on every shape together (gengamma's and burr's powers of X, the ratio of two
densities of ncf, nct and ncx2, tukeylambda's two logarithms, genhyperbolic's Bessel quotient at |b| = a), so no shape's value
decides it for any law whose row is not a polynomial of its shapes; such a row costs a few elementwise operations. A row that is a
number (0, 1, 1/3) evaluates nothing.

PRECISION (lane w1026, 2026-12-29: THE FLOAT64 WIDTH). The session's width is float32, and until lane w1026 so was every
operation between the laws' own float64 functions. A rule's program here is now written in float64 (`RuleGraph.wide`,
autograd/wide.mojo; ~/mojolearn-evidence/w915a/needs.txt item 4): each input is widened once (exact), every operation and every
function between is float64, the functions read and answer float64 words with no rounding, and each gradient is rounded to
float32 ONCE, at its end. The guard is the same graph in the same width. What it costs: a launch an operation as before, two more
at a chain's ends and twice the words a value; each array stays at its own extents until an operation broadcasts it, as in the
float32 program. What remains
of the list below is only what float64 itself loses (the same terms with 1e-16 for 1e-7) and the float32 the INPUTS are: an X or a
shape given in float32 is that float32 number exactly, so a derivative that is steep in it (psi(1 - 2 / c) beside c = 2) is the
derivative at the float32 c; and the ANSWER a row reads is the float32 tensor the node gave (the list's last line stands).
The sines, cosines and tanh of three rows (levy_stable's mean, wrapcauchy's and foldnorm's quantiles) are
still float32 operations (each is a factor of its derivative, never a term of a difference that loses digits). What the float32 program lost, relative to the derivative unless said otherwise
(kept: it is why the width is taken, and what a rule that does not take it still loses):
  v' of burr, burr12, fisk, gengamma, mielke, invweibull, kappa3 and weibull at a large power c: V is of the size 1 / c^2 and the
      terms M^2 (B - A) of the size 1 / c, so 1e-7 c; burr's, burr12's, gengamma's and mielke's in d or a are second differences
      of digammas, 1e-7 c^2. Beside c = 2, where the variance ends, psi(1 - 2 / c) loses 1e-7 / (1 - 2 / c)
  m' and v' of truncpareto in c as c nears 1: 1e-7 / log(c), for c - m is a difference of rounded numbers near 1 (in b both keep
      their digits: the differences of three truncated means are taken by their series while (|b - 1| + 1) log(c) < 1)
  v' of genextreme, genhalflogistic and tukeylambda beside |c| = 0.05, where the series ends: 1e-5
  v' of nct in nc at a large df: 2e-7 df; of every m, v and h whose M is read from an answer with a loc: 6e-8 |loc| / (scale M)
State: none. Unsafe memory operations: none."""
from autograd.program import OpsProgram
from autograd.nn_cbw import _split_nodes
from autograd.function_node_words import FnGuard
from autograd.function_rule_kit import RuleCall
from metricsfn.rules_laws import fn_law_words, law_named
from metricsfn.rules_laws_table import LAW_RULES
from autograd.function_rules_expr import (
    RuleGraph, RuleNode, rule_cut, rule_row, rule_build, rule_diff, RULE_G_NUMBER, RULE_G_PART, RULE_OPS_ABS, RULE_OPS_LOG,
)
# lane w927a: that module's public names (the laws' rules and these are written with the same steps), under the short ones
# the bodies below use
from autograd.function_rules_expr import RuleArgs as _Args
from autograd.function_rules_expr import rule_argument as _argument
from autograd.function_rules_expr import rule_array_names as _array_names
from autograd.function_rules_expr import rule_condition as _condition
from autograd.function_rules_expr import rule_finish as _finish
from autograd.function_rules_expr import rule_slice as _slice
from autograd.function_rules_expr import rule_value_at as _value_at
from metricsfn.rules_laws import rule_stable_turn as _stable_turn

#: the six rules' numbers (autograd/function_rules.mojo `_built`): after lane w917's 8930 to 8949, before lane w919's 8968 on
#: (lane w927, the join: they were 8930 to 8935, which lane w917's audit took too)
comptime FN_RULE_QUANTILES = 8950
#: (audit w1097a: four more, 8956 to 8959, the functions that are a quantile or a summary by another name)
comptime FN_RULE_QUANTILES_LAST = 8959
comptime _PPF = 0
comptime _ISF = 1
comptime _MEAN = 2
comptime _VAR = 3
comptime _STD = 4
comptime _ENTROPY = 5
comptime _MEDIAN = 6
comptime _SUPPORT = 7
comptime _INTERVAL = 8
comptime _STATS = 9


def _form_at(rule: Int, output: Int) -> Int:
    """Which quantile or summary (_PPF .. _ENTROPY) output `output` of the function of `rule` is, -1 for one without a rule:
    THE SAME FUNCTIONS BY ANOTHER NAME (audit w1097a). median is ppf(1/2); support's two ends are ppf(0) and ppf(1), interval's
    ppf((1 - c) / 2) and ppf((1 + c) / 2), c the confidence; stats' first two answers are mean and var."""
    var form = rule - FN_RULE_QUANTILES
    if form <= _ENTROPY:
        return form if output == 0 else -1
    if form == _MEDIAN:
        return _PPF if output == 0 else -1
    if form == _STATS:
        return _MEAN if output == 0 else (_VAR if output == 1 else -1)
    return _PPF if output <= 1 else -1


#: law | dX/dshape (empty: LAW_RULES' ratio) | the lower end's derivative in each shape | the upper end's (empty: 0) | dX/dq at
#: the lower end | at the upper end (empty: 1 / f there)
comptime QUANTILE_RULES: StaticString = """
genextreme||where(lt(c,0),-1/(c*c),0)|where(gt(c,0),-1/(c*c),0)||where(gt(c,1),0,where(eq(c,1),1,1/0))
genhalflogistic|||-1/(c*c)||where(gt(c,1),0,where(eq(c,1),0.5,1/0))
genpareto|||where(lt(c,0),1/(c*c),0)||where(lt(c,-1),0,where(eq(c,-1),1,1/0))
johnsonsb|-X*(1-X)/b&((1-X)*entr(X)-X*entr(1-X))/b||||
kappa4||where(gt(h,0),pow(h,-k-1),0)&where(gt(h,0),ldp(-X,k),where(lt(k,0),-1/(k*k),0))|0&where(gt(k,0),-1/(k*k),0)|where(gt(h,0),where(gt(h,1),0,where(eq(h,1),1,1/0)),where(gt(h*k,1),0,where(eq(h*k,1),pow(-h,1-k),1/0)))|where(gt(k,1),0,where(eq(k,1),1,1/0))
kstwo||||where(eq(n,1),0.5,1/0)|
loguniform||1&0|0&1||
truncexpon|||1||
truncnorm||1&0|0&1||
truncpareto|||0&1||
truncweibull_min||0&1&0|0&0&1||
tukeylambda||where(gt(lam,0),1/(lam*lam),0)|where(gt(lam,0),-1/(lam*lam),0)|where(gt(lam,1),1,where(eq(lam,1),2,1/0))|where(gt(lam,1),1,where(eq(lam,1),2,1/0))
vonmises_line||||6.283185307179586*i0e(kappa)*exp(2*kappa)|6.283185307179586*i0e(kappa)*exp(2*kappa)
wrapcauchy|||||6.283185307179586*(1-c)/(1+c)
"""

#: the laws on the whole line at every shape: no rounding of X leaves the support
comptime LINE_LAWS: StaticString = """
cauchy,crystalball,dgamma,dweibull,exponnorm,genhyperbolic,genlogistic,gennorm,gumbel_l,gumbel_r,hypsecant,jf_skew_t|
johnsonsu,landau,laplace,laplace_asymmetric,levy_stable,loggamma,logistic,moyal,nct,norm,norminvgauss,pearson3|
powernorm,skewcauchy,skewnorm,t,vonmises|
"""

comptime SUMMARY_RULES: StaticString = """
argus|chi*(C3+2*M*V)|chi*(C4-V*V+2*M*C3)|-
beta|S=a+b;b/(S*S)&-a/(S*S)|S=a+b;V*((b-a)/(a*S)-1/(S+1))&V*((a-b)/(b*S)-1/(S+1))|S=a+b;T=polygamma(1,S)+gent(S);gent(a)-T&gent(b)-T
betaprime|1/(b-1)&-a/((b-1)*(b-1))|(2*a+b-1)/((b-2)*(b-1)*(b-1))&V*(1/(a+b-1)-1/(b-2)-2/(b-1))|S=a+b;T=polygamma(1,S)-gent(S);gent(a)+T&gent(b)+T-2*polygamma(1,b)
bradford|L=log1p(c);U=L*L;where(lt(L,1),-(L/c)*(L/c)*(0.08333333333333333+U*(0.002777777777777778+U*(0.0000496031746031746+U*0.0000005511463844797178))),1/(c*c)-1/(U*(1+c)))|L=log1p(c);U=L*L;where(lt(L,1.5),L*(-0.002777777777777778+U*(0.00013227513227513228-U*(0.00000496031746031746-U*(0.00000016701405589559617-U*(0.000000005284190138687493-U*0.00000000016059043836821613))))),(1/U-(1+c)/(c*c)-V)/L)/(1+c)|-log1p(c)*V/(1+c)
burr|T=1/c;Q=digamma(d+T);-T*T*M*(Q-digamma(1-T))&M*(Q-digamma(d))|T=1/c;Q=digamma(d+T);W=digamma(d+2*T);A=Q-digamma(1-T);B=W-digamma(1-2*T);E=digamma(d);-2*T*T*(V*B+M*M*(B-A))&V*(W-E)+M*M*(W-2*Q+E)|-(digamma(d)+0.5772156649015329)/(c*c)-1/c&polygamma(1,d+1)+polygamma(1,d)/c-1/d
burr12|T=1/c;Q=digamma(d-T);-T*T*M*(digamma(1+T)-Q)&M*(Q-digamma(d))|T=1/c;Q=digamma(d-T);W=digamma(d-2*T);A=digamma(1+T)-Q;B=digamma(1+2*T)-W;E=digamma(d);-2*T*T*(V*B+M*M*(B-A))&V*(W-E)+M*M*(W-2*Q+E)|(digamma(d)+0.5772156649015329)/(c*c)-1/c&(1-1/c)*polygamma(1,d)-1/d-1/(d*d)
chi|J=0.5*df;N=1/J;D=where(ge(J,4),N*(0.5+N*(0.125-N*N*(0.015625-N*N*(0.0078125-N*N*0.00830078125)))),digamma(J+0.5)-digamma(J));0.5*M*D|J=0.5*df;N=1/J;D=df-V;where(ge(J,4),V/df-D*N*N*(0.125-N*N*(0.015625-N*N*(0.0078125-N*N*0.00830078125))),1-D*(digamma(J+0.5)-digamma(J)))|J=0.5*df;0.5*gent(J)-0.25*polygamma(1,J)
chi2|1|2|0.5*gent(0.5*df)
crystalball|E=exp(-0.5*beta*beta);P=1.2533141373155003*(1+erf(0.7071067811865476*beta));Y=m/beta;I=Y/(m-1);J=Y*I/(m-2);T=E*(1-beta*I-J)/(P+E*I);~T&~T|E=exp(-0.5*beta*beta);P=1.2533141373155003*(1+erf(0.7071067811865476*beta));Y=m/beta;I=Y/(m-1);J=Y*I/(m-2);W=P+E*I;A=E*(1-beta*I-J)/W;T=(P-beta*E+E*(beta*beta*I+2*beta*J+2*Y*J/(m-3)))/W-A*A;~T&~T|E=exp(-0.5*beta*beta);P=1.2533141373155003*(1+erf(0.7071067811865476*beta));I=m/(beta*(m-1));W=P+E*I;T=log(W)+(0.5*(P-beta*E)+E*I*(0.5*beta*beta+m/(m-1)))/W;~T&~T
dgamma|0|2*a+1|gent(a)
dpareto_lognorm|M&s*M&-M/(a*(a-1))&M/(b*(b+1))|E=V+M*M;2*V&2*s*(V+E)&-2*(V+E/(a-2))/(a*(a-1))&2*(V-E/(b+2))/(b*(b+1))|1&-&-&-
dweibull|0|-2*V*digamma(1+2/c)/(c*c)|0.5772156649015329/(c*c)-1/c
erlang|1|1|gent(a)
exponnorm|1|2*K|-
exponpow|-|-|W=2*(exponpow.entropy(1)-exponpow.entropy(2)-0.6931471805599453);-1/b-W/(b*b)
exponweib|-|-|W=2*(exponweib.entropy(a,1)-exponweib.entropy(a,2)-0.6931471805599453);-&-1/c-W/(c*c)
f|0&-2/((dfd-2)*(dfd-2))|S=dfn+dfd-2;-V*(dfd-2)/(dfn*S)&V*(1/S-4/(dfd*(dfd-2))-1/(dfd-4))|P=0.5*dfn;Q=0.5*dfd;T=polygamma(1,P+Q)-gent(P+Q);0.5*(gent(P)+T)-1/dfn&0.5*(gent(Q)+T)-polygamma(1,Q)+1/dfd
fatiguelife|c|c*(5*c*c+2)|-
fisk|T=1/c;-T*T*M*(digamma(1+T)-digamma(1-T))|T=1/c;A=digamma(1+T)-digamma(1-T);B=digamma(1+2*T)-digamma(1-2*T);-2*T*T*(V*B+M*M*(B-A))|-1/c
foldcauchy|-|-|P=1+c*c;c/(P*(1+sqrt(P)))
foldnorm|erf(0.7071067811865476*c)|2*((c+M)*erfc(0.7071067811865476*c)-0.7978845608028654*exp(-0.5*c*c))|-
gamma|1|1|gent(a)
gausshyper|T=a/(a+b)*hyp2f1(c,a+1,a+b+1,-z)/hyp2f1(c,a,a+b,-z);-&-&-&~T|W=hyp2f1(c,a,a+b,-z);A=a/(a+b)*hyp2f1(c,a+1,a+b+1,-z)/W;T=a/(a+b)*((a+1)/(a+b+1))*hyp2f1(c,a+2,a+b+2,-z)/W-A*A;-&-&-&~T|-
genextreme|where(lt(abs(c),0.1),-(0.989055995327973+c*(-1.814958152161772+c*(2.9451842605032+c*(-3.92798027561258+c*(4.96574557310638+c*(-5.976010562654586+c*(6.986739856481903-c*7.99220214097564))))))),-(M+(1-c*M)*digamma(1+c))/c)|E=1.6449340668482264-c*(2.4041138063191885-c*(3.7881313179889837-c*(6.2215665308602194-c*(10.512544973839308-c*(18.15028699287461-c*(31.879456059284731-c*56.78047559347799))))));F=-2.4041138063191885+c*(7.576262635977967-c*(18.664699592580658-c*(42.05017989535723-c*(90.75143496437305-c*(191.27673635570839-c*397.46332915434593)))));B=c*c*E;U=c*(2*E+c*F);Q=digamma(1+c);W=digamma(1+2*c);P=1-c*M;where(lt(abs(c),0.05),2*Q*V+P*P*(F*exprel(B)+0.5*E*U*hyp1f1(2,3,B)),2*V*(W-1/c)+2*P*P*(W-Q)/(c*c))|-0.5772156649015329
gengamma|T=1/c;Q=digamma(a+T);M*(Q-digamma(a))&-T*T*M*Q|T=1/c;Q=digamma(a+T);W=digamma(a+2*T);E=digamma(a);V*(W-E)+M*M*(W-2*Q+E)&-2*T*T*(V*W+M*M*(W-Q))|T=1/c;gent(a)+(T-1)*polygamma(1,a)&-T*T*digamma(a)-T
genhalflogistic|0.5*(polygamma(1,1+0.5*c)-polygamma(1,0.5+0.5*c))|D=0.5*(polygamma(1,1+0.5*c)-polygamma(1,0.5+0.5*c));E=0.5*(polygamma(1,1+c)-polygamma(1,0.5+c));B=genhalflogistic.mean(2*c);-2*M*D+where(lt(c,0.05),-10.818512128436348+c*(53.03383845184577-c*(174.98155868044366-c*(488.83334128352781-c*(1250.668213103-c*3036.51819)))),2*(D-2*E)/c-2*(M-B)/(c*c))|-1.3862943611198906
genhyperbolic|Z=sqrt((a-b)*(a+b));R=kve(p+1,Z)/(Z*kve(p,Z));Q=(1+2*(p+1)*R)/(Z*Z)-R*R;-&-a*b*Q&R+b*b*Q|Z=sqrt((a-b)*(a+b));R=kve(p+1,Z)/(Z*kve(p,Z));S=(1+2*(p+1)*R)/(Z*Z);W=(R+2*(p+2)*S)/(Z*Z);Q=S-R*R;T=W-3*R*S+2*R*R*R;-&-a*(Q+b*b*T)&b*(3*Q+b*b*T)|-
geninvgauss|-&M/b-V|-&-2*((p+1)*V/b+M*(M/b-V))|-
genlogistic|polygamma(1,c)|polygamma(2,c)|polygamma(1,c+1)-1/c
gennorm|0|V*(digamma(1+1/beta)-3*digamma(1+3/beta))/(beta*beta)|-(1+digamma(1+1/beta))/(beta*beta)
genpareto|M*M|2*V*(1/(1-c)+1/(1-2*c))|1
gompertz|M-1/c|V-M*M|-M
halfgennorm|M*(digamma(1+1/beta)-2*digamma(1+2/beta))/(beta*beta)|W=digamma(1+1/beta);Q=digamma(1+2/beta);T=digamma(1+3/beta);(V*(W-3*T)+M*M*(4*Q-3*T-W))/(beta*beta)|-(1+digamma(1+1/beta))/(beta*beta)
invgamma|-M*M|-V*(2/(a-1)+1/(a-2))|gent(a)-2*polygamma(1,a)
invgauss|1|3*mu*mu|3*gompertz.mean(2/mu)/(mu*mu)
invweibull|T=1/c;T*T*M*digamma(1-T)|T=1/c;W=digamma(1-2*T);2*T*T*(V*W+M*M*(W-digamma(1-T)))|-0.5772156649015329/(c*c)-1/c
jf_skew_t|S=a+b;D=a-b;Q=0.5*sqrt(S)/(poch(a-0.5,0.5)*poch(b-0.5,0.5));Q*(D*(0.5/S+digamma(a-0.5)-digamma(a))+1)&Q*(D*(0.5/S+digamma(b-0.5)-digamma(b))-1)|S=a+b;D=a-b;Q=0.5*sqrt(S)/(poch(a-0.5,0.5)*poch(b-0.5,0.5));E=V+M*M;P=0.25*S/((a-1)*(b-1));E*(1/S-1/(a-1))+P*(1+2*D)-2*M*Q*(D*(0.5/S+digamma(a-0.5)-digamma(a))+1)&E*(1/S-1/(b-1))+P*(1-2*D)-2*M*Q*(D*(0.5/S+digamma(b-0.5)-digamma(b))-1)|S=a+b;T=2*polygamma(1,S)-gent(S)+0.5/S;gent(a)+T-1.5*polygamma(1,a)&gent(b)+T-1.5*polygamma(1,b)
johnsonsu|Q=a/b;W=exp(0.5/(b*b))*0.5*(exp(Q)+exp(-Q));-W/b&(W*Q-M/(b*b))/b|W=exp(1/(b*b));E=expm1(1/(b*b));Q=2*a/b;P=0.5*(exp(Q)+exp(-Q));S=0.5*(expm1(Q)-expm1(-Q));E*W*S/b&-W*(((2*W-1)*P+1)/(b*b)+E*S*a/b)/b|-
kappa3|T=1/a;-T*T*M*(log(a)-1+2*digamma(1+2*T)-digamma(1+T)-digamma(1-T))|T=1/a;A=digamma(1+T);B=digamma(1+2*T);D=digamma(1+3*T);E=digamma(1-T);F=digamma(1-2*T);-T*T*(V*(2*log(a)-2+3*D-2*F-A)+M*M*(3*D-4*B+A+2*(E-F)))|T=1/a;-T*T*(log(a)-0.42278433509846713+digamma(1+T)+(1+T)*polygamma(1,1+T))
kappa4|-|-|L=where(lt(abs(h),0.1),-h*(0.5-h*(0.08333333333333333-h*h*(0.008333333333333333-h*h*0.003968253968253968))),where(gt(h,0),-log(h)-digamma(1+1/h),-log(-h)-digamma(-1/h)))-0.5772156649015329;F=where(lt(abs(h),0.1),-0.5+h*(0.16666666666666666-h*h*(0.03333333333333333-h*h*0.023809523809523808)),where(gt(h,0),polygamma(1,1+1/h),-polygamma(1,-1/h))/(h*h)-1/h);-1-(1-k)*F&L
laplace_asymmetric|-1-1/(kappa*kappa)|2*(kappa-1/(kappa*kappa*kappa))|(kappa-1)*(kappa+1)/(kappa*(kappa*kappa+1))
levy_stable|T=sin(1.5707963267948966*alpha)/cos(1.5707963267948966*alpha);-1.5707963267948966*O*beta*(1+T*T)&-O*T|-|-
loggamma|polygamma(1,c)|polygamma(2,c)|gent(c)-polygamma(1,c)
loglaplace|Q=(c-1)*(c+1);-2*c/(Q*Q)|Q=c*c;2*c*V*(1/Q+2/(2*Q+1)-1/(Q-4)-2/(Q-1))|-1/c
lognorm|s*M|2*s*(2*V+exp(s*s))|1/s
loguniform|L=log1p((b-a)/a);(M/a-1)/L&(1-M/b)/L|L=log1p((b-a)/a);(V-(M-a)*(M-a))/(a*L)&((b-M)*(b-M)-V)/(b*L)|L=log1p((b-a)/a);(0.5-1/L)/a&(0.5+1/L)/b
lomax|-M*M|V*(1/c-2/(c-1)-1/(c-2))|-(1+1/c)/c
mielke|T=1/s;D=k*T;Q=digamma(D+T);A=Q-digamma(D);T*M*A&-T*M*(D*A+T*(Q-digamma(1-T)))|T=1/s;D=k*T;Q=digamma(D+T);W=digamma(D+2*T);E=digamma(D);B=V*(W-E)+M*M*(W-2*Q+E);F=W-digamma(1-2*T);A=Q-digamma(1-T);T*B&-T*(D*B+2*T*(V*F+M*M*(F-A)))|T=1/s;D=k*T;E=polygamma(1,D+1)+T*polygamma(1,D)-1/D;T*E&-T*(D*E+T*(digamma(D)+0.5772156649015329)+1)
nakagami|N=1/nu;X=where(ge(nu,4),N*N*(0.125-N*N*(0.015625-N*N*(0.0078125-N*N*0.00830078125))),digamma(nu+0.5)-digamma(nu)-0.5*N);M*X|N=1/nu;X=where(ge(nu,4),N*N*(0.125-N*N*(0.015625-N*N*(0.0078125-N*N*0.00830078125))),digamma(nu+0.5)-digamma(nu)-0.5*N);-2*(1-V)*X|gent(nu)-0.5*(polygamma(1,nu)+1/nu)
ncf|S=dfd-2;-dfd*nc/(dfn*dfn*S)&-2*(dfn+nc)/(dfn*S*S)&dfd/(dfn*S)|S=dfd-2;T=dfn+S;B=T*(dfn+2*nc)+nc*nc;V*((dfn+2*nc+T)/B-2/dfn)&V*((dfn+2*nc)/B-4/(dfd*S)-1/(dfd-4))&2*V*(T+nc)/B|-
nct|P=1/(df-1);Q=P*P;X=where(ge(df,8),-0.5/df*P-Q*(0.25-Q*(0.125-Q*(0.25-Q*1.0625))),0.5*(1/df+digamma(0.5*df-0.5)-digamma(0.5*df)));M*X&where(gt(df,10000000),1,sqrt(0.5*df)/poch(0.5*df-0.5,0.5))|P=1/(df-1);Q=P*P;X=where(ge(df,8),-0.5/df*P-Q*(0.25-Q*(0.125-Q*(0.25-Q*1.0625))),0.5*(1/df+digamma(0.5*df-0.5)-digamma(0.5*df)));W=where(gt(df,10000000),1,sqrt(0.5*df)/poch(0.5*df-0.5,0.5));-2*(nc*nc+1)/((df-2)*(df-2))-2*M*M*X&2*nc*(1+2/(df-2)-W*W)|-
ncx2|1&1|2&4|-
norminvgauss|S=(a-b)*(a+b);Z=1/(S*sqrt(S));-a*b*Z&a*a*Z|S=(a-b)*(a+b);Z=1/(S*sqrt(S));-a*(a*a+2*b*b)*Z/S&3*a*a*b*Z/S|-
pareto|-1/((b-1)*(b-1))|V*(1/b-2/(b-1)-1/(b-2))|-(1+1/b)/b
pearson3|0|0|N=0.25*skew*skew;A=1/N;where(lt(N,0.125),-0.25*skew*(0.6666666666666666+N*(0.3333333333333333+N*(0.06666666666666667-N*(0.06666666666666667+N*(0.047619047619047616-N*0.047619047619047616))))),(1-2*A*gent(A))/skew)
powerlaw|1/((a+1)*(a+1))|2*V*(1/(a*(a+2))-1/(a+1))|(1/a-1)/a
powerlognorm|-|-|-&1/s+powernorm.mean(c)
rdist|0|-1/((c+1)*(c+1))|gent(0.5*c)-gent(c)-polygamma(1,c)
recipinvgauss|-1/(mu*mu)|-1/(mu*mu)|-gompertz.mean(2/mu)/(mu*mu)
rel_breitwigner|U=sqrt(rho*rho+1);M*((rho/U-0.5)/U+0.5/rho+cauchy.pdf(rho)/cauchy.cdf(rho))|U=sqrt(rho*rho+1);U+rho*rho/U-2*M*M*((rho/U-0.5)/U+0.5/rho+cauchy.pdf(rho)/cauchy.cdf(rho))|U=sqrt(rho*rho+1);W=U+rho;0.5/rho+(2*(3.141592653589793*(cauchy.cdf(W)-0.5)/W-1/(1+W*W))-0.5)/U
rice|Z=0.25*b*b;0.6266570686577501*b*(i0e(Z)+i1e(Z))|Z=0.25*b*b;N=1/(b*b);where(gt(b,6.5),N/b*(1+N*(2+N*(8.25+N*51))),2*b*(1-0.6266570686577501*M*(i0e(Z)+i1e(Z))))|-
skewcauchy|-|-|0
skewnorm|P=1/(1+a*a);0.7978845608028654*P*sqrt(P)|P=1/(1+a*a);-1.2732395447351628*a*P*P|-
studentized_range|P=1/(df-1);Q=P*P;X=where(ge(df,8),-0.5/df*P-Q*(0.25-Q*(0.125-Q*(0.25-Q*1.0625))),0.5*(1/df+digamma(0.5*df-0.5)-digamma(0.5*df)));-&M*X|P=1/(df-1);Q=P*P;X=where(ge(df,8),-0.5/df*P-Q*(0.25-Q*(0.125-Q*(0.25-Q*1.0625))),0.5*(1/df+digamma(0.5*df-0.5)-digamma(0.5*df)));-&-2*((V+M*M)/(df*(df-2))+M*M*X)|-
t|0|-2/((df-2)*(df-2))|N=1/df;where(ge(df,8),-N*N*(1+N*(0.5-N*(0.5+N*(0.5-N*(1.5+N*(1.5-N*8.5)))))),0.25*(df+1)*(polygamma(1,0.5*df+0.5)-polygamma(1,0.5*df))+0.5*N)
trapezoid|P=1+d-c;(M-0.6666666666666666*c)/P&(0.3333333333333333*(1+2*d)-M)/P|P=1+d-c;E=V+M*M;(E-0.5*c*c-2*M*(M-0.6666666666666666*c))/P&(0.16666666666666666*(1+d*(2+3*d))-E-2*M*(0.3333333333333333*(1+2*d)-M))/P|P=1+d-c;(c-d)/(P*P)&(d-c)/(P*P)
triang|0.3333333333333333|0.05555555555555555*(2*c-1)|0
truncexpon|(b-M)/expm1(b)|((b-M)*(b-M)-V)/expm1(b)|L=-b-log(-expm1(-b));exp(L)*(1-H-L)
truncnorm|P=truncnorm.pdf(a,a,b);Q=truncnorm.pdf(b,a,b);where(eq(P,0),0,P*(M-a))&where(eq(Q,0),0,Q*(b-M))|P=truncnorm.pdf(a,a,b);Q=truncnorm.pdf(b,a,b);where(eq(P,0),0,P*(V-(M-a)*(M-a)))&where(eq(Q,0),0,Q*((b-M)*(b-M)-V))|P=truncnorm.pdf(a,a,b);Q=truncnorm.pdf(b,a,b);where(eq(P,0),0,P*(H+log(P)-1))&where(eq(Q,0),0,Q*(1-H-log(Q)))
truncpareto|Z=log(c);U=-abs(b)*Z;W=-abs(b-1)*Z;A=0.5*hyp1f1(2,3,U)/exprel(U);B=0.5*hyp1f1(2,3,W)/exprel(W);Y=b-1;K=Z*Z;M*Z*where(lt((abs(Y)+1)*Z,1),-Z*(0.08333333333333333-K*(0.001388888888888889*(1+3*Y*(Y+1))-K*(0.00003306878306878307*(1+Y*(5+Y*(10+Y*(10+5*Y))))-K*0.0000008267195767195768*(1+Y*(7+Y*(21+Y*(35+Y*(35+Y*(21+7*Y))))))))),where(lt(b,0),1-A,A)-where(lt(b,1),1-B,B))&truncpareto.pdf(c,b,c)*(c-M)|Z=log(c);U=-abs(b)*Z;W=-abs(b-1)*Z;Y=-abs(b-2)*Z;A=0.5*hyp1f1(2,3,U)/exprel(U);B=0.5*hyp1f1(2,3,W)/exprel(W);D=0.5*hyp1f1(2,3,Y)/exprel(Y);P=where(lt(b,0),1-A,A);Q=where(lt(b,1),1-B,B);S=where(lt(b,2),1-D,D);J=b-1;N=J*J;K=Z*Z;F=lt((abs(J)+1)*Z,1);G=where(F,-Z*(0.16666666666666666-K*(0.001388888888888889*(2+6*N)-K*(0.00003306878306878307*(2+N*(20+10*N))-K*(0.0000008267195767195768*(2+N*(42+N*(70+14*N)))-K*0.0000000208767569878681*(2+N*(72+N*(252+N*(168+18*N)))))))),P-S);E=where(F,-J*Z*K*(0.008333333333333333-K*(0.00003306878306878307*(10+20*N)-K*(0.0000008267195767195768*(14+N*(70+42*N))-K*0.0000000208767569878681*(18+N*(168+N*(252+72*N)))))),2*Q-S-P);Z*(V*G+M*M*E)&truncpareto.pdf(c,b,c)*((c-M)*(c-M)-V)|L=truncpareto.logpdf(c,b,c);-(b+1)*truncexpon.var(abs(b)*log(c))/(b*b)&exp(L)*(1-H-L)
truncweibull_min|-&truncweibull_min.pdf(a,c,a,b)*(M-a)&truncweibull_min.pdf(b,c,a,b)*(b-M)|-&truncweibull_min.pdf(a,c,a,b)*(V-(M-a)*(M-a))&truncweibull_min.pdf(b,c,a,b)*((b-M)*(b-M)-V)|P=truncweibull_min.pdf(a,c,a,b);Q=truncweibull_min.pdf(b,c,a,b);-&where(eq(P,0),0,P*(H+log(P)-1))&where(eq(Q,0),0,Q*(1-H-log(Q)))
tukeylambda|0|E=1.6449340668482264-lam*(2.4041138063191885-lam*(3.7881313179889837-lam*(6.2215665308602194-lam*(10.512544973839308-lam*(18.15028699287461-lam*(31.879456059284731-lam*56.78047559347799))))));F=-2.4041138063191885+lam*(7.576262635977967-lam*(18.664699592580658-lam*(42.05017989535723-lam*(90.75143496437305-lam*(191.27673635570839-lam*397.46332915434593)))));B=lam*lam*E;U=lam*(2*E+lam*F);N=1+2*lam;where(lt(abs(lam),0.05),2*(F*exprel(-B)-0.5*E*U*hyp1f1(2,3,-B)-V)/N,-(2*V+4/lam*(1/(N*N)+beta(1+lam,1+lam)*(digamma(1+lam)-digamma(2+2*lam))))/lam)|-
vonmises,vonmises_line|0|-|N=1/kappa;A=i1e(kappa)/i0e(kappa);where(gt(kappa,12),-N*(0.5+N*(0.25+N*(0.375+N*(0.78125+N*2.03125)))),A-kappa*(1-A)*(1+A))
weibull_min,weibull_max|T=1/c;-T*T*M*digamma(1+T)|T=1/c;W=digamma(1+2*T);-2*T*T*(V*W+M*M*(W-digamma(1+T)))|0.5772156649015329/(c*c)-1/c
wrapcauchy|0|-4*log1p(-c)/c|-2*c/((1-c)*(1+c))
"""


def _form_of(method: String) -> Int:
    if method == "ppf":
        return _PPF
    if method == "isf":
        return _ISF
    if method == "mean":
        return _MEAN
    if method == "var":
        return _VAR
    if method == "std":
        return _STD
    if method == "entropy":
        return _ENTROPY
    if method == "median":
        return _MEDIAN
    if method == "support":
        return _SUPPORT
    if method == "interval":
        return _INTERVAL
    if method == "stats":
        return _STATS
    return -1


def fn_quantile_find(name: String) raises -> Int:
    """The rule of a continuous distribution's quantile or summary ('stats.gamma.ppf', and median, support, interval and
    stats, which are those by another name: `_form_at`), -1 for any other function. Once per function node per session."""
    if not name.startswith("stats."):
        return -1
    var parts = rule_cut(name, ord("."))
    if len(parts) != 3:
        return -1
    var form = _form_of(parts[2])
    var row = String("")
    if form < 0 or rule_row(LAW_RULES, parts[1], row) < 0:
        return -1
    return FN_RULE_QUANTILES + form


def _parts_of(column: String, mut head: String) raises -> List[String]:
    """A column's expressions, one a shape; `head` the parts they share, each with its semicolon."""
    var view = column.as_bytes()
    var last = 0
    for i in range(len(view)):  # small-loop(one row's bytes, once per rule bound)
        if Int(view[i]) == ord(";"):
            last = i + 1
    head = _slice(column, 0, last)
    return rule_cut(_slice(column, last, len(view)), ord("&"))


def _summary_column(law: String, form: Int) raises -> String:
    """The column of SUMMARY_RULES for a summary, "-" for a law without a line."""
    var row = String("")
    if rule_row(SUMMARY_RULES, law, row) < 0:
        return String("-")
    var columns = rule_cut(law_named(row), ord("|"))
    if form == _MEAN:
        return columns[1].copy()
    return columns[3].copy() if form == _ENTROPY else columns[2].copy()


def _quantile_columns(law: String) raises -> List[String]:
    """The five columns of QUANTILE_RULES, empty for a law without a line."""
    var row = String("")
    var none = rule_row(QUANTILE_RULES, law, row) < 0
    var columns = List[String]()
    if not none:
        columns = rule_cut(law_named(row), ord("|"))
    var texts = List[String]()
    for k in range(5):  # small-loop(the line's columns)
        texts.append(String("") if none else columns[1 + k].copy())
    return texts^


def _serves(law: String, form: Int, count: Int) raises -> List[Bool]:
    """Which of the law's `count` shapes the rule of `form` serves."""
    var served = List[Bool]()
    if form <= _ISF:
        var row = String("")
        _ = rule_row(LAW_RULES, law, row)
        var columns = rule_cut(row, ord("|"))
        var marks = rule_cut(columns[1], ord(","))
        for j in range(count):  # small-loop(the law's shapes: at most four)
            served.append(not marks[j].endswith("-"))
        return served^
    var head = String("")
    var parts = _parts_of(_summary_column(law, form), head)
    for j in range(count):  # small-loop(the law's shapes)
        served.append(j < len(parts) and parts[j] != "-")
    return served^


def _held(mut g: RuleGraph, value: Int) -> Int:
    """A node of the value of `value` that depends on nothing: what `rule_diff` holds fixed or differentiates in."""
    var none = List[Int]()
    return g.named(String("held"), none, value)


def _not_number(mut g: RuleGraph, d: Int) -> Int:
    """1 where `d` is not a number, else 0."""
    var one = g.number(1.0)
    var is_one = g.compare(0, d, d)
    return g.sub(one, is_one)


def _with(first: String, shapes: List[String]) -> List[String]:
    var keys = List[String]()
    keys.append(first.copy())
    for j in range(len(shapes)):  # small-loop(the law's shapes)
        keys.append(shapes[j].copy())
    return keys^


def _with_id(first: Int, ids: List[Int]) -> List[Int]:
    var all: List[Int] = [first]
    for j in range(len(ids)):  # small-loop(the law's shapes)
        all.append(ids[j])
    return all^


def fn_quantile_programs(rule: Int, call: RuleCall, needs: List[Bool], mut forward: OpsProgram, mut backward: OpsProgram,
                         mut saved: List[Int], mut guard: FnGuard) raises -> Bool:
    """The rule of one quantile or summary (module note): its backward program, what the forward saves for it and, with a
    gradient in a shape, its guard. False (the refusal; nothing is written): a shape the law's row refuses, or an argument
    that is not one of the law's. Once per node, output and set of shapes."""
    var asked_as = rule - FN_RULE_QUANTILES
    var form = _form_at(rule, call.output)
    if call.complex or form < 0:
        return False
    var name_parts = rule_cut(call.name, ord("."))
    var law = name_parts[1].copy()
    var row = String("")
    if rule_row(LAW_RULES, law, row) < 0:
        return False
    var columns = rule_cut(law_named(row), ord("|"))
    var shapes = _array_names(columns[1])
    var served = _serves(law, form, len(shapes))
    var a = _Args(call.array_keys, call.array_inputs, len(call.in_shapes))
    var loc_at = _value_at(call.array_keys, String("loc"))
    var scale_at = _value_at(call.array_keys, String("scale"))
    var loc = _argument(a, call.keys, call.values, call.array_keys, String("loc"), False, 0.0)
    var scale = _argument(a, call.keys, call.values, call.array_keys, String("scale"), False, 1.0)
    if loc < 0 or scale < 0:
        return False
    var has_loc = loc_at >= 0 or call.at("loc") >= 0
    var has_scale = scale_at >= 0 or call.at("scale") >= 0
    var tensors = (1 if loc_at >= 0 else 0) + (1 if scale_at >= 0 else 0)
    var shape_at = List[Int]()
    var ids = List[Int]()
    var asked = List[Bool]()
    var wanted = False
    for j in range(len(shapes)):  # small-loop(the law's shapes: at most four)
        var k = _value_at(call.array_keys, shapes[j])
        var shape_id = _argument(a, call.keys, call.values, call.array_keys, shapes[j], True, 0.0)
        if shape_id < 0:
            return False
        if k >= 0:
            tensors += 1
        shape_at.append(k)
        ids.append(shape_id)
        asked.append(k >= 0 and needs[call.array_inputs[k]])
        if asked[j] and not served[j]:
            return False
        wanted = wanted or asked[j]
    var q_at = -1
    var q = -1
    if asked_as == _MEDIAN:
        q = a.g.number(0.5)
    elif asked_as == _SUPPORT:
        q = a.g.number(Float64(call.output))
    elif form <= _ISF:
        var key = String("confidence") if asked_as == _INTERVAL else String("q")
        q_at = _value_at(call.array_keys, key)
        q = _argument(a, call.keys, call.values, call.array_keys, key, True, 0.0)
        if q < 0:
            return False
        if asked_as == _INTERVAL:  # (the part of the law below the end)
            var one = a.g.number(1.0)
            var half = a.g.number(0.5)
            var twice = a.g.sub(one, q) if call.output == 0 else a.g.add(one, q)
            q = a.g.mul(half, twice)
        if q_at >= 0:
            tensors += 1
    if len(call.array_keys) != tensors:
        return False
    var for_loc = loc_at >= 0 and needs[call.array_inputs[loc_at]]
    var for_scale = scale_at >= 0 and needs[call.array_inputs[scale_at]]
    # (the law's own functions run on the node's device, levy_stable's in the node's parameterization)
    a.g.tail = call.device_text()
    # lane w1026: THE FLOAT64 WIDTH (module note PRECISION): these derivatives are differences of the laws' own float64
    # function values, so the operations between them are float64 too, rounded once (autograd/wide.mojo)
    a.g.wide = True
    var extra = fn_law_words(call.keys, call.values)
    # (R - loc) / scale, the answer itself where neither is given (`RuleGraph` folds a loc of 0 and a scale of 1): the
    # standard law's quantile or mean without a second call of it
    var moved = a.g.sub(a.answer, loc)
    var raw = a.g.div(moved, scale)
    var zero = a.g.number(0.0)
    var masked = a.g.compare(0, a.incoming, zero)  # a place the loss does not read: 0, not 0 times an infinite slope
    var worst = -1
    if for_loc:
        # (a variance, a deviation and an entropy do not move with the loc)
        var whole = a.incoming if form <= _MEAN else zero
        a.give(loc_at, whole)
    if form <= _ISF:
        var for_q = q_at >= 0 and needs[call.array_inputs[q_at]]
        if for_q or wanted:
            var own = _quantile_columns(law)
            var one = a.g.number(1.0)
            var at_zero = a.g.compare(0, q, zero)
            var at_one = a.g.compare(0, q, one)
            var at_lower = at_zero if form == _PPF else at_one
            var at_upper = at_one if form == _PPF else at_zero
            var standard = raw
            if law == "levy_stable" and has_scale and call.text("parameterization", String("S1")) != "S0":
                # S1's variable at alpha = 1 is moved by 2 beta log(scale) / pi too
                var keys = _with(String("scale"), shapes)
                var shift = rule_build(a.g, String("where(eq(alpha,1),0.6366197723675814*beta*log(scale),0)"), keys,
                                       _with_id(scale, ids))[0]
                standard = a.g.sub(raw, shift)
            # an end float32 rounds past, or a loc or scale whose rounding X carries: X is held inside the support
            var skipped = String("")
            var rounds = own[3].byte_length() > 0 or own[4].byte_length() > 0
            if (rounds or has_loc or has_scale) and rule_row(LINE_LAWS, law, skipped) < 0:
                standard = _held_inside(a.g, law, shapes, ids, a.answer, scale, raw, at_lower, at_upper)
            if for_q:
                var density = a.g.call(String("stats.") + law + ".pdf", _with(String("x"), shapes), _with_id(standard, ids),
                                       extra)
                var slope = a.g.div(scale, density)
                if rounds:
                    var ends = _with(String("X"), shapes)
                    var at_ends = _with_id(standard, ids)
                    if own[4].byte_length() > 0:
                        var upper = rule_build(a.g, own[4], ends, at_ends)[0]
                        var spread = a.g.mul(scale, upper)
                        slope = a.g.choose(at_upper, spread, slope)
                    if own[3].byte_length() > 0:
                        var lower = rule_build(a.g, own[3], ends, at_ends)[0]
                        var spread = a.g.mul(scale, lower)
                        slope = a.g.choose(at_lower, spread, slope)
                if form == _ISF:
                    var minus = a.g.number(-1.0)
                    slope = a.g.mul(minus, slope)
                if asked_as == _INTERVAL:  # (dq / dc)
                    var share = a.g.number(-0.5 if call.output == 0 else 0.5)
                    slope = a.g.mul(share, slope)
                var pulled = a.g.mul(a.incoming, slope)
                var gradient = a.g.choose(masked, zero, pulled)
                a.give(q_at, gradient)
            if wanted:
                worst = _quantile_shapes(a, law, columns, own, shapes, ids, served, asked, shape_at, scale, standard,
                                         masked, at_lower, at_upper)
        if for_scale:
            # (levy_stable at alpha = 1 in S1: raw is X + 2 beta log(scale) / pi, and dR / dscale 2 beta / pi more: the
            # term the scale adds in the cdf's rule; the number 0 for every other law)
            var turn = _stable_turn(a.g, law, call.keys, call.values, shapes, ids)
            var turned = a.g.add(raw, turn)
            var pulled = a.g.mul(a.incoming, turned)
            var gradient = a.g.choose(masked, zero, pulled)
            a.give(scale_at, gradient)
    else:
        worst = _summary(a, call, law, form, shapes, ids, asked, shape_at, scale, has_scale, scale_at, for_scale, wanted,
                         raw, masked, extra)
    _finish(a.g, a.slots, a.grads, call.in_shapes, call.in_ids, call.out_shape, forward, backward, saved)
    guard = FnGuard()
    if worst >= 0:
        var condition = OpsProgram()
        _condition(a.g, worst, a.slots, call.in_shapes, call.in_ids, call.out_shape, condition)
        if form <= _ISF:
            guard.text = ("a quantile is infinite or not a number (q is 0 or 1 where the support has no end, or outside [0, 1], or "
                          + String("a shape parameter is outside its domain), or has no derivative in a shape parameter in ")
                          + "float32")
        else:
            guard.text = String("the value is infinite or not a number, or has no derivative in a shape parameter in float32")
        swap(guard.program, condition)
        _split_nodes(guard.program, guard.ints, guard.fs)
    return True


def _held_inside(mut g: RuleGraph, law: String, shapes: List[String], ids: List[Int], answer: Int, scale: Int, raw: Int,
                 at_lower: Int, at_upper: Int) raises -> Int:
    """X, read from the answer as `raw`, inside the law's support: its own ends at q = 0 and 1, elsewhere at least one rounding
    of the answer (1.2e-7 |R| / scale) from them (module note). `support` is the law's own and costs a few comparisons an element."""
    var one = g.number(1.0)
    var none = String("")
    # (the scale of 1 is given for the laws without a shape: a function node reads at least one array)
    var low = g.call(String("stats.") + law + ".support", _with(String("scale"), shapes), _with_id(one, ids), none)
    var parts: List[Int] = [low]
    var second = RuleNode(RULE_G_PART,parts^)
    second.ints.append(1)
    var high = g.put(second^)
    var over = g.div(answer, scale)
    var size = g.unary(RULE_OPS_ABS, over)
    var rounding = g.number(1.1920928955078125e-07)
    var width = g.mul(rounding, size)
    var least = g.add(low, width)
    var most = g.sub(high, width)
    var below = g.compare(2, raw, least)
    var raised = g.choose(below, least, raw)
    var above = g.compare(1, raised, most)
    var held = g.choose(above, most, raised)
    var upper = g.choose(at_upper, high, held)
    return g.choose(at_lower, low, upper)


def _quantile_shapes(mut a: _Args, law: String, columns: List[String], own: List[String], shapes: List[String],
                     ids: List[Int], served: List[Bool], asked: List[Bool], shape_at: List[Int], scale: Int,
                     standard: Int, masked: Int, at_lower: Int, at_upper: Int) raises -> Int:
    """The gradients of a quantile in the shapes that are asked (module note, d/dshape and THE ENDS); the node that is not 0
    where one of them does not exist. `own`: the law's columns of QUANTILE_RULES."""
    var held = _held(a.g, standard)
    var names = _with(String("X"), shapes)
    var values = _with_id(held, ids)
    var zero = a.g.number(0.0)
    var minus = a.g.number(-1.0)
    # an infinite end: no shape moves it, and none has a derivative there
    var size = a.g.unary(RULE_OPS_ABS, standard)
    var most = a.g.number(3.4028234e38)
    var endless = a.g.compare(1, size, most)
    var at_end = a.g.add(at_lower, at_upper)
    var infinite = a.g.mul(at_end, endless)
    # (a q or a shape outside its domain, which a derivative at an end does not show)
    var unread = _not_number(a.g, a.answer)
    var worst = a.g.add(infinite, unread)
    var direct = own[0].byte_length() > 0
    var ratios = columns[3].startswith("r:")
    var text = own[0].copy()
    if not direct:
        text = _slice(columns[3], 2 if ratios else 0, columns[3].byte_length())
    var made = rule_build(a.g, text, names, values)
    var next = 0
    for j in range(len(shapes)):  # small-loop(the law's shapes)
        if not served[j]:
            continue
        var here = next  # (the column holds the served shapes only)
        next += 1
        if not asked[j]:
            continue
        var d: Int
        if direct:
            d = made[here]
        elif ratios:
            d = a.g.mul(minus, made[here])
        else:
            var along = rule_diff(a.g, made[0], ids[j])
            var across = rule_diff(a.g, made[0], held)
            var slope = a.g.div(along, across)
            d = a.g.mul(minus, slope)
        if len(columns) > 4:
            # (the law's end, pole or corner at X = 0: F(0) does not depend on a shape, so neither does the quantile there)
            var corner = a.g.compare(0, held, zero)
            d = a.g.choose(corner, zero, d)
        var lower = zero
        var upper = zero
        if own[1].byte_length() > 0:
            lower = rule_build(a.g, own[1], names, values)[j]
        if own[2].byte_length() > 0:
            upper = rule_build(a.g, own[2], names, values)[j]
        var near = a.g.choose(at_upper, upper, d)
        d = a.g.choose(at_lower, lower, near)
        var fails = _not_number(a.g, d)
        worst = a.g.add(worst, fails)
        var spread = a.g.mul(scale, d)
        var pulled = a.g.mul(a.incoming, spread)
        var gradient = a.g.choose(masked, zero, pulled)
        a.give(shape_at[j], gradient)
    return worst


def _summary(mut a: _Args, call: RuleCall, law: String, form: Int, shapes: List[String], ids: List[Int], asked: List[Bool],
             shape_at: List[Int], scale: Int, has_scale: Bool, scale_at: Int, for_scale: Bool, wanted: Bool, raw: Int,
             masked: Int, extra: String) raises -> Int:
    """The gradients of a mean, variance, deviation or entropy in the scale and the shapes (module note, THE SUMMARIES); the
    node that is not 0 where one in a shape does not exist, -1 when none is asked. `raw`: (the answer - loc) / scale."""
    var zero = a.g.number(0.0)
    var path = String("stats.") + law
    var column = String("")
    if wanted:
        column = _summary_column(law, form)
    # the standard law's mean: the answer's own, or where a row reads it (a node nothing reads is not written)
    var mean = raw
    if form != _MEAN and wanted:
        mean = a.g.call(path + ".mean", shapes, ids, extra)
    # the answer over the scale: a deviation's or half a variance's derivative in it
    var share = a.g.div(a.answer, scale)
    if for_scale:
        var d: Int
        if form == _MEAN:
            d = mean
        elif form == _VAR:
            var two = a.g.number(2.0)
            d = a.g.mul(two, share)
        elif form == _STD:
            d = share
        else:
            var one = a.g.number(1.0)
            d = a.g.div(one, scale)
        # (an infinite mean or variance at a place the loss does not read gives 0, not 0 times infinity)
        var pulled = a.g.mul(a.incoming, d)
        var gradient = a.g.choose(masked, zero, pulled)
        a.give(scale_at, gradient)
    if not wanted:
        return -1
    # the names a row may use
    var names = List[String]()
    var values = List[Int]()
    for j in range(len(shapes)):  # small-loop(the law's shapes)
        names.append(shapes[j].copy())
        values.append(ids[j])
    names.append(String("M"))
    values.append(mean)
    var variance: Int
    if form == _VAR:
        variance = a.g.div(share, scale)
    elif form == _STD:
        variance = a.g.mul(share, share)
    else:
        variance = a.g.call(path + ".var", shapes, ids, extra)
    names.append(String("V"))
    values.append(variance)
    if form == _ENTROPY:
        var entropy = a.answer
        if has_scale:
            var log_scale = a.g.unary(RULE_OPS_LOG, scale)
            entropy = a.g.sub(a.answer, log_scale)
        names.append(String("H"))
        values.append(entropy)
    if column.find("C3") >= 0:
        # the moments about the mean, by the law's own moment of the variable moved by it
        var minus = a.g.number(-1.0)
        var back = a.g.mul(minus, mean)
        var keys = _with(String("loc"), shapes)
        var moved = _with_id(back, ids)
        names.append(String("C3"))
        # (moment's order is one of its arrays, as SciPy broadcasts it: a number of the call itself is {"@array": 3}. Given
        # as a named value it was refused when the program ran; lane w935, round r47)
        values.append(a.g.call(path + ".moment", keys, moved, extra + ", \"order\": {\"@array\": 3}"))
        names.append(String("C4"))
        values.append(a.g.call(path + ".moment", keys, moved, extra + ", \"order\": {\"@array\": 4}"))
    if law == "levy_stable":
        names.append(String("O"))
        values.append(a.g.number(1.0 if call.text("parameterization", String("S1")) == "S0" else 0.0))
    var head = String("")
    var parts = _parts_of(column, head)
    # no derivative in a shape where the value itself is not a finite number
    var one = a.g.number(1.0)
    var itself = a.g.sub(a.answer, a.answer)
    var finite = a.g.compare(0, itself, zero)
    var worst = a.g.sub(one, finite)
    for j in range(len(shapes)):  # small-loop(the law's shapes)
        if not asked[j]:
            continue
        var d: Int
        if parts[j].startswith("~"):
            var whole = rule_build(a.g, head + _slice(parts[j], 1, parts[j].byte_length()), names, values)[0]
            d = rule_diff(a.g, whole, ids[j])
        else:
            d = rule_build(a.g, head + parts[j], names, values)[0]
        if a.g.nodes[d].op != RULE_G_NUMBER:
            var fails = _not_number(a.g, d)
            worst = a.g.add(worst, fails)
        var spread = d
        if form == _MEAN:
            spread = a.g.mul(scale, d)
        elif form == _VAR:
            var square = a.g.mul(scale, scale)
            spread = a.g.mul(square, d)
        elif form == _STD:
            # scale v' / (2 sqrt(v)), sqrt(v) the answer over the scale
            var half = a.g.number(0.5)
            var part = a.g.mul(half, d)
            var over = a.g.div(part, share)
            spread = a.g.mul(scale, over)
        var gradient = a.g.mul(a.incoming, spread)
        a.give(shape_at[j], gradient)
    return worst


def fn_quantile_words(name: String) raises -> String:
    """What a refusal adds for a quantile or a summary of a continuous distribution: the arguments its rule serves, nothing for
    any other function (error path only)."""
    var rule = fn_quantile_find(name)
    if rule < 0:
        return String("")
    var asked_as = rule - FN_RULE_QUANTILES
    var form = _form_at(rule, 0)
    var law = rule_cut(name, ord("."))[1].copy()
    var row = String("")
    _ = rule_row(LAW_RULES, law, row)
    var shapes = _array_names(rule_cut(row, ord("|"))[1])
    var served = _serves(law, form, len(shapes))
    var text = String(". Its rule serves real values, and gradients with respect to ")
    if asked_as == _STATS:
        text = String(". Its rule serves the mean and the variance, and gradients with respect to ")
    if asked_as <= _ISF:
        text += "q, "
    elif asked_as == _INTERVAL:
        text += "confidence, "
    text += "loc, scale"
    for j in range(len(shapes)):  # small-loop(the law's shapes)
        if served[j]:
            text += ", " + shapes[j]
    return text + " only: the others have no closed form in the library's functions"
