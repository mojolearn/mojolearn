# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DERIVATIVES OF THE ELEMENTWISE SPECIAL FUNCTIONS (lane w881, 2026-12-25; every row derived a second time and
its edges by lane w893; docs/plans/SCIENTIFIC_COMPOSITION.md part (d) T4, group r1). One table: a row a function (and
one a further output, `airy#1`), each argument's partial derivative written as an expression
(autograd/function_rules_expr.mojo THE EXPRESSIONS) of the function's own arguments and its answer R. The one rule that
reads it is `fn_special_programs` there: the gradient of an argument is the incoming gradient times its expression,
summed over the axes the argument was broadcast along.

  name[,another name of the same function][#output] | its arrays in order (`k:0`: 0 when not given) | a derivative each

"-": this argument has no derivative here. A backward that needs one is refused in words naming the function; the
argument given as data (a tensor that requires no gradient) is served.

THE EDGES. Where a derivative is infinite, or exists from one side only, the row answers the infinity or that side's
limit (entr at 0: +inf; xlogy in x at (0, 0): -inf; an end of a support). Where the value is finite and no derivative
exists the row answers no number and SPECIAL_GUARDS says when, for a refusal in words before any gradient is written:
  function.argument | the condition, an expression that is not 0 there | the words
Where the function itself has no finite value (a pole, a point outside its domain) the answer already says so.

WHICH FUNCTIONS HAVE NO ROW, AND WHY (every function of core/schema/functions/special*.json was read):
  - a complex answer, whose tensor has a last axis (real, imaginary) while an expression is one real value: wofz, hankel1,
    hankel1e, hankel2, hankel2e, h1vp, h2vp, kelvin, lambertw, modfresnelp, modfresnelm (sph_harm_y's rule is
    signal/rules_special_written.mojo's, lane w1097); and any function given a complex argument. Of a real argument the parts of hankel1, h1vp and kelvin are jv and yv, jvp and yvp, and
    ber to keip, which have rows
  - zetac, voigt_profile: signal/rules_special_written.mojo has their rules (lane w919)
  - an integral for a derivative, a sum over points that no expression of one element holds: the inverses in an order or a
    shape (stdtridf, bdtrik, bdtrin, btdtria, btdtrib, fdtridfd, gdtrib, nbdtrik, nbdtrin, pdtrik, chdtriv, chndtridf,
    nctdtridf, ncfdtridfn, ncfdtridfd), whose rule is signal/rules_shapes.mojo's; mathieu_a, mathieu_b, pro_cv and obl_cv
    (their rows here name their arguments, for the rows that call them), and elliprj: signal/rules_characteristic.mojo's
    (lane w1247)
  - ellip_harm, ellip_harm_2, ellip_normal: signal/rules_ellipsoidal.mojo; the nodes of roots_jacobi and its kin, and
    Mathieu's coefficients: signal/rules_characteristic.mojo
  - legendre_p, assoc_legendre_p, sph_legendre_p: the answer has one more axis than its arguments, the value and its
    derivatives in turn; eval_legendre and lpmv are the elementwise functions
  - functions of whole numbers (factorial2, factorialk, stirling2, bernoulli, euler) and those that answer tables,
    zeros, nodes or coefficients (the *_zeros, roots_*, *_seq, *_all, *_coef functions, lqn, lqmn, lmbda, riccati_*):
    not elementwise functions of a real argument
In a row with derivatives, "-" stands beside
  - an order or a shape whose derivative is no function of the library: the order of a Bessel, Struve, parabolic cylinder,
    zeta, polygamma or exponential integral function, the shapes of the incomplete gamma and beta functions and of the laws
    built on them (served beside this table: signal/rules_shapes.mojo), the parameters of 1F1, 2F1 and U, wright_bessel's a and b,
    besselpoly's lmb and nu, the parameters q, c and cv of the wave functions
  - a whole number: the degree of a polynomial, a number of trials or of samples, diric's n, multigammaln's d
A polynomial's own parameters (Jacobi's alpha and beta, the shifted ones' p and q, Gegenbauer's and Laguerre's alpha) have a
derivative that the function itself answers (its argument `derivative`, core/special_orth_slope_d64.mojo).

NUMERICS. float32, the session's width; a function of the library called here is computed in float64 and rounded once.
Where the plain form subtracts nearly equal numbers the row takes one that does not, from the library where it has the
function: dawsn and exprel through 1F1, erfcx through U, log_ndtr and ndtri_exp through erfcx, sinc through the
spherical j_1, the elliptic integrals, ellipj and agm through R_D, besselpoly through itself at the next power, the
inverse Box-Cox forms through 2F1. Without such a function, by the element's value, the same on every vendor: a
difference of two digammas is taken by its asymptotic series where both arguments are 8 or more; the scaled Airy
functions beyond 8 and the scaled Bessel functions beyond 40 by the asymptotic series of their logarithmic derivative
(DLMF 9.7, 10.40, 10.41); diric near a whole turn by the series of the cotangent; it2i0k0 below 0.3 (every constant with
its derivation: ~/mojolearn-evidence/w893/constants.tsv). What float32 still loses: the phase pi z^2 / 2 of fresnel (about
1e-7 z^2), log_wright_bessel (1e-7 of the logarithm's size), the angular wave functions' slopes near |x| = 1 (1e-7 / (1 -
x^2)).
Constants: 1.1283791670955126 = 2 / sqrt(pi); 0.5641895835477563 = 1 / sqrt(pi); 0.8862269254527580 = sqrt(pi) / 2;
0.3989422804014327 = 1 / sqrt(2 pi); 2.5066282746310002 = sqrt(2 pi); 0.7978845608028654 = sqrt(2 / pi);
1.2533141373155003 = sqrt(pi / 2); 0.6366197723675814 = 2 / pi; 0.017453292519943295 = pi / 180; 6.28125 +
0.0019353071795864769 = 2 pi.
State: none; no code but the tables."""

#: THE DISTRIBUTIONS WHOSE FUNCTIONS THE ROWS BELOW CALL (the slope of an incomplete beta function is a beta density), each with the
#: arrays of its density: what a call `beta.pdf(x,a,b)` is written with (autograd/function_rules_expr.mojo `_library`; lane w1119).
#: The rows' own data and no list of the laws: another law is named with its arrays where it is called, `cauchy.pdf[x](z)`
comptime SPECIAL_LAWS: StaticString = """
beta|x,a,b
gamma|x,a
t|x,df
chi2|x,df
f|x,dfn,dfd
kstwobign|x
ksone|x,n
ncx2|x,df,nc
nct|x,df,nc
ncf|x,dfn,dfd,nc
tukeylambda|x,lam
"""

comptime SPECIAL_RULES: StaticString = """
erf|z|1.1283791670955126*exp(-z*z)
erfc|x|-1.1283791670955126*exp(-x*x)
erfcx|x|where(gt(x,1),-0.5641895835477563*x*hyperu(1.5,1.5,x*x),2*x*R-1.1283791670955126)
erfi|z|1.1283791670955126*exp(z*z)
dawsn|x|hyp1f1(1,0.5,-x*x)
erfinv|y|0.886226925452758*exp(R*R)
erfcinv|y|-0.886226925452758*exp(R*R)
ndtr|x|0.3989422804014327*exp(-0.5*x*x)
log_ndtr|x|0.7978845608028654/erfcx(-0.7071067811865476*x)
ndtri|y|2.5066282746310002*exp(0.5*R*R)
ndtri_exp|y|1.2533141373155003*erfcx(-0.7071067811865476*R)
owens_t|h,a|W=where(eq(h,0)+eq(a,0),0,a*h);-0.19947114020071635*exp(-0.5*h*h)*erf(0.7071067811865476*W)|W=where(eq(h,0)+eq(a,0),0,a*h);0.15915494309189535*exp(-0.5*(h*h+W*W))/(1+a*a)
fresnel|z|sin(1.5707963267948966*z*z)
fresnel#1|z|cos(1.5707963267948966*z*z)
gammaln|x|digamma(x)
loggamma|z|digamma(z)
gamma|z|R*digamma(z)
rgamma|z|where(le(z,0)*eq(R,0),cos(3.141592653589793*(z-2*floor(0.5*z)))*gamma(1-z),-R*digamma(z))
multigammaln|a,d|P=floor(0.5*d+0.5);Q=floor(0.5*d);U=a+1;V=U-P;W=a+0.5;T=W-Q;P*(digamma(U)-1)+(V-1)*where(ge(U,8)*ge(V,8)*lt(abs(P),0.5*V),log1p(P/V)+P/(U*V)*(0.5+(1/U+1/V)*(0.08333333333333333-0.008333333333333333*(1/(U*U)+1/(V*V)))),digamma(U)-digamma(V))+Q*(digamma(W)-1)+(T-1)*where(ge(W,8)*ge(T,8)*lt(abs(Q),0.5*T),log1p(Q/T)+Q/(W*T)*(0.5+(1/W+1/T)*(0.08333333333333333-0.008333333333333333*(1/(W*W)+1/(T*T)))),digamma(W)-digamma(T))|-
digamma,psi|z|polygamma(1,z)
polygamma|n,x|-|polygamma(n+1,x)
gammasgn|x|0
round|x|0
beta|a,b|U=a;V=a+b;D=-b;P=le(V,0)*eq(V,floor(V));E=P*le(U,0)*eq(U,floor(U));where(P*(1-E),gamma(a)*gamma(b)*cos(3.141592653589793*(V-2*floor(0.5*V)))*gamma(1-V),R*where(ge(U,8)*ge(V,8)*lt(abs(D),0.5*V),log1p(D/V)+D/(U*V)*(0.5+(1/U+1/V)*(0.08333333333333333-0.008333333333333333*(1/(U*U)+1/(V*V)))),digamma(where(E,1-U,U))-digamma(where(E,1-V,V))))|U=b;V=a+b;D=-a;P=le(V,0)*eq(V,floor(V));E=P*le(U,0)*eq(U,floor(U));where(P*(1-E),gamma(a)*gamma(b)*cos(3.141592653589793*(V-2*floor(0.5*V)))*gamma(1-V),R*where(ge(U,8)*ge(V,8)*lt(abs(D),0.5*V),log1p(D/V)+D/(U*V)*(0.5+(1/U+1/V)*(0.08333333333333333-0.008333333333333333*(1/(U*U)+1/(V*V)))),digamma(where(E,1-U,U))-digamma(where(E,1-V,V))))
betaln|a,b|U=a;V=a+b;D=-b;E=le(V,0)*eq(V,floor(V))*le(U,0)*eq(U,floor(U));where(ge(U,8)*ge(V,8)*lt(abs(D),0.5*V),log1p(D/V)+D/(U*V)*(0.5+(1/U+1/V)*(0.08333333333333333-0.008333333333333333*(1/(U*U)+1/(V*V)))),digamma(where(E,1-U,U))-digamma(where(E,1-V,V)))|U=b;V=a+b;D=-a;E=le(V,0)*eq(V,floor(V))*le(U,0)*eq(U,floor(U));where(ge(U,8)*ge(V,8)*lt(abs(D),0.5*V),log1p(D/V)+D/(U*V)*(0.5+(1/U+1/V)*(0.08333333333333333-0.008333333333333333*(1/(U*U)+1/(V*V)))),digamma(where(E,1-U,U))-digamma(where(E,1-V,V)))
poch|z,m|U=z+m;V=z;D=m;P=le(V,0)*eq(V,floor(V));E=P*le(U,0)*eq(U,floor(U));where(P*(1-E),cos(3.141592653589793*(V-2*floor(0.5*V)))*gamma(1-V)*gamma(U),R*where(ge(U,8)*ge(V,8)*lt(abs(D),0.5*V),log1p(D/V)+D/(U*V)*(0.5+(1/U+1/V)*(0.08333333333333333-0.008333333333333333*(1/(U*U)+1/(V*V)))),digamma(where(E,1-U,U))-digamma(where(E,1-V,V))))|U=z+m;where(le(z,0)*eq(z,floor(z))*le(U,0)*eq(U,floor(U)),log(-1),R*digamma(U))
binom|x,y|U=x+1;V=x-y+1;D=y;where(le(V,0)*eq(V,floor(V)),cos(3.141592653589793*(V-2*floor(0.5*V)))*beta(U,1-V),R*where(ge(U,8)*ge(V,8)*lt(abs(D),0.5*V),log1p(D/V)+D/(U*V)*(0.5+(1/U+1/V)*(0.08333333333333333-0.008333333333333333*(1/(U*U)+1/(V*V)))),digamma(U)-digamma(V)))|U=x-y+1;V=y+1;D=x-y-y;where(le(U,0)*eq(U,floor(U)),-cos(3.141592653589793*(U-2*floor(0.5*U)))*beta(x+1,1-U),where(le(V,0)*eq(V,floor(V)),cos(3.141592653589793*(V-2*floor(0.5*V)))*beta(x+1,1-V),R*where(ge(U,8)*ge(V,8)*lt(abs(D),0.5*V),log1p(D/V)+D/(U*V)*(0.5+(1/U+1/V)*(0.08333333333333333-0.008333333333333333*(1/(U*U)+1/(V*V)))),digamma(U)-digamma(V))))
comb|N,k|U=N+1;V=N-k+1;D=k;where(eq(R,0),0,R*where(ge(U,8)*ge(V,8)*lt(abs(D),0.5*V),log1p(D/V)+D/(U*V)*(0.5+(1/U+1/V)*(0.08333333333333333-0.008333333333333333*(1/(U*U)+1/(V*V)))),digamma(U)-digamma(V)))|U=N-k+1;V=k+1;D=N-k-k;where(eq(R,0),0,R*where(ge(U,8)*ge(V,8)*lt(abs(D),0.5*V),log1p(D/V)+D/(U*V)*(0.5+(1/U+1/V)*(0.08333333333333333-0.008333333333333333*(1/(U*U)+1/(V*V)))),digamma(U)-digamma(V)))
perm|N,k|U=N+1;V=N-k+1;D=k;where(eq(R,0),0,R*where(ge(U,8)*ge(V,8)*lt(abs(D),0.5*V),log1p(D/V)+D/(U*V)*(0.5+(1/U+1/V)*(0.08333333333333333-0.008333333333333333*(1/(U*U)+1/(V*V)))),digamma(U)-digamma(V)))|where(eq(R,0),0,R*digamma(N-k+1))
factorial|n|where(eq(R,0),0,R*digamma(n+1))
zeta|x,q:1|-|-x*zeta(x+1,q)
expit|x|sigmoid(x)*sigmoid(-x)
logit|x|1/(x*(1-x))
log_expit|x|sigmoid(-x)
softplus|x|sigmoid(x)
log1p|x|1/(1+x)
expm1|x|exp(x)
exp2|x|0.6931471805599453*R
exp10|x|2.302585092994046*R
cosm1|x|-sin(x)
exprel|x|0.5*hyp1f1(2,3,x)
cbrt|x|1/(3*R*R)
powm1|x,y|where(eq(y,0),0,y*pow(x,y-1))|where(eq(x,0)*gt(y,0),0,(R+1)*log(x))
sinc|x|where(lt(abs(x),0.5),-3.141592653589793*spherical_jn(1,3.141592653589793*x),(cos(3.141592653589793*(x-2*floor(0.5*x)))-R)/x)
diric|x,n|K=floor(0.15915494309189535*x+0.5);T=0.5*((x-6.28125*K)-0.0019353071795864769*K);U=n*T;Y=U*U;Z=T*T;where(lt(abs(U),0.5),0.5*R*(T*(0.3333333333333333+Z*(0.022222222222222223+Z*(0.0021164021164021165+Z*(0.00021164021164021165+Z*0.000021377799155576934))))-n*U*(0.3333333333333333+Y*(0.022222222222222223+Y*(0.0021164021164021165+Y*(0.00021164021164021165+Y*0.000021377799155576934))))),0.5*(cos(0.5*n*x)-R*cos(0.5*x))/sin(0.5*x))|-
sindg|x|0.017453292519943295*cosdg(x)
cosdg|x|-0.017453292519943295*sindg(x)
tandg|x|0.017453292519943295*(1+R*R)
cotdg|x|-0.017453292519943295*(1+R*R)
radian|d,m,s|0.017453292519943295|0.0002908882086657216|0.00000484813681109536
xlogy|x,y|log(y)|where(eq(x,0),0,x/y)
xlog1py|x,y|log1p(y)|where(eq(x,0),0,x/(1+y))
entr|x|-log(x)-1
rel_entr|x,y|Q=x/y;where(eq(y,0),1/abs(y),1+where(gt(Q,1/1e30)*lt(Q,1e30),log(Q),log(x)-log(y)))|where(eq(x,0),0,-x/y)
kl_div|x,y|Q=x/y;where(eq(y,0),1/abs(y),where(gt(Q,0.5)*lt(Q,2),log1p((x-y)/y),where(gt(Q,1/1e30)*lt(Q,1e30),log(Q),log(x)-log(y))))|where(eq(x,0),1,(y-x)/y)
huber|delta,r|where(le(abs(r),delta),0,abs(r)-delta)|where(le(abs(r),delta),r,delta*sign(r))
pseudo_huber|delta,r|V=r/delta;S=sqrt(1+V*V);where(ge(abs(r),1e10*abs(delta)),abs(r),r*(V/S)*(V/(S+1))*(V/(S+1)))|V=r/delta;where(ge(abs(r),1e10*abs(delta)),delta*sign(r),r/sqrt(1+V*V))
boxcox|x,lmbda|pow(x,lmbda-1)|L=log(x);where(eq(x,0)*gt(lmbda,0),1/(lmbda*lmbda),0.5*L*L*hyp1f1(2,3,lmbda*L))
boxcox1p|x,lmbda|where(eq(lmbda,1),1,exp((lmbda-1)*log1p(x)))|L=log1p(x);where(eq(x,-1)*gt(lmbda,0),1/(lmbda*lmbda),0.5*L*L*hyp1f1(2,3,lmbda*L))
inv_boxcox|y,lmbda|W=1+lmbda*y;where(eq(W,0),pow(W,1/lmbda-1),R/W)|V=lmbda*y;W=1+V;where(eq(W,0),y/lmbda*pow(W,1/lmbda-1),R*where(lt(abs(V),0.5),-0.5*y*(y*hyp2f1(2,2,3,-V)),(V/W-log1p(V))/(lmbda*lmbda)))
inv_boxcox1p|y,lmbda|W=1+lmbda*y;where(eq(W,0),pow(W,1/lmbda-1),inv_boxcox(y,lmbda)/W)|V=lmbda*y;W=1+V;where(eq(W,0),y/lmbda*pow(W,1/lmbda-1),inv_boxcox(y,lmbda)*where(lt(abs(V),0.5),-0.5*y*(y*hyp2f1(2,2,3,-V)),(V/W-log1p(V))/(lmbda*lmbda)))
wrightomega|z|R/(1+R)
agm|a,b|A=abs(a);C=abs(b);L=where(ge(A,C),A,C);Q=where(ge(A,C),C,A)/L;P=Q*Q;W=0.6366197723675814*where(lt(Q,0.0001),1,0.3333333333333333*P*elliprd(0,1,P))*abs(R)/L;where(eq(a,0),where(eq(b,0),0,1/abs(a)),R*where(ge(A,C),1-W,W)/a)|A=abs(a);C=abs(b);L=where(ge(A,C),A,C);Q=where(ge(A,C),C,A)/L;P=Q*Q;W=0.6366197723675814*where(lt(Q,0.0001),1,0.3333333333333333*P*elliprd(0,1,P))*abs(R)/L;where(eq(b,0),where(eq(a,0),0,1/abs(b)),R*where(ge(A,C),W,1-W)/b)
expi|x|W=exp(0.5*x);W*(W/x)
exp1|z|-exp(-z)/z
expn|n,x|-|where(eq(n,0),-R*(1+1/x),-expn(n-1,x))
shichi|x|0.5*(exprel(x)+exprel(-x))
shichi#1|x|A=abs(x);W=exp(0.5*A);0.5*(W*(W/x)+exp(-A)/x)
sici|x|where(eq(x,0),1,sin(x)/x)
sici#1|x|cos(x)/x
spence|z|where(eq(z,1),-1,where(lt(z,0.5),log(z),log1p(z-1))/(1-z))
airy|z|airy#1(z)
airy#1|z|z*airy(z)
airy#2|z|airy#3(z)
airy#3|z|z*airy#2(z)
airye|z|S=1.5/(z*sqrt(z));where(gt(z,8),-R/z*(0.25-S*(0.10416666666666667-S*(0.10416666666666667-S*(0.15986689814814814-S*0.32696759259259257)))),airye#1(z)+sqrt(z)*R)
airye#1|z|S=1.5/(z*sqrt(z));where(gt(z,8),R/z*(0.25-S*(0.14583333333333334-S*(0.14583333333333334-S*(0.21166087962962962-S*0.40914351851851855)))),z*airye(z)+sqrt(z)*R)
airye#2|z|S=1.5/(z*sqrt(z));where(gt(z,8),-R/z*(0.25+S*(0.10416666666666667+S*(0.10416666666666667+S*(0.15986689814814814+S*0.32696759259259257)))),airye#3(z)-where(gt(z,0),sqrt(z),0)*R)
airye#3|z|S=1.5/(z*sqrt(z));where(gt(z,8),R/z*(0.25+S*(0.14583333333333334+S*(0.14583333333333334+S*(0.21166087962962962+S*0.40914351851851855)))),z*airye#2(z)-where(gt(z,0),sqrt(z),0)*R)
itairy|x|airy(x)
itairy#1|x|airy#2(x)
itairy#2|x|airy(-x)
itairy#3|x|airy#2(-x)
jv,jn,jve|v,z|-|0.5*(jv(v-1,z)-jv(v+1,z))
yv,yve|v,z|-|0.5*(yv(v-1,z)-yv(v+1,z))
yn|n,x|-|0.5*(yv(n-1,x)-yv(n+1,x))
iv|v,z|-|0.5*(iv(v-1,z)+iv(v+1,z))
ive|v,z|-|A=abs(z);B=v/A;K=sqrt(1+B*B);H=1/(A*K);P=B*B/(K*K);where(gt(A,40)*gt(A,-v),sign(z)*R*(B*B/(K+1)-H*(0.5+H*(0.1875-P*0.7291666666666666+H*(0.17578125-P*(1.8046875-P*2.172309027777778))))/(K*(1+H*(0.125-P*0.20833333333333334+H*(0.0703125-P*(0.4010416666666667-P*0.3342013888888889)))))),0.5*(ive(v-1,z)+ive(v+1,z))-sign(z)*R)
kv|v,z|-|-0.5*(kv(v-1,z)+kv(v+1,z))
kve|v,z|-|B=v/z;K=sqrt(1+B*B);H=1/(z*K);P=B*B/(K*K);where(gt(z,40),-R*(B*B/(K+1)+H*(0.5-H*(0.1875-P*0.7291666666666666-H*(0.17578125-P*(1.8046875-P*2.172309027777778))))/(K*(1-H*(0.125-P*0.20833333333333334-H*(0.0703125-P*(0.4010416666666667-P*0.3342013888888889)))))),R-0.5*(kve(v-1,z)+kve(v+1,z)))
kn|n,x|-|-0.5*(kv(n-1,x)+kv(n+1,x))
j0|x|-j1(x)
j1|x|0.5*(j0(x)-jv(2,x))
y0|x|-y1(x)
y1|x|y0(x)-R/x
i0|x|i1(x)
i0e|x|S=1/abs(x);where(gt(abs(x),40),-sign(x)*R*S*(0.5+S*(0.125+S*(0.125+S*0.1953125))),i1e(x)-sign(x)*R)
i1|x|0.5*(i0(x)+iv(2,x))
i1e|x|S=1/abs(x);where(gt(abs(x),40),-sign(x)*R*S*(0.5-S*(0.375+S*(0.375+S*0.4921875))),0.5*(i0e(x)+ive(2,x))-sign(x)*R)
k0|x|-k1(x)
k1|x|-k0(x)-R/x
k0e|x|S=1/x;where(gt(x,40),-R*S*(0.5-S*(0.125-S*(0.125-S*0.1953125))),R-k1e(x))
k1e|x|S=1/x;where(gt(x,40),-R*S*(0.5+S*(0.375-S*(0.375-S*0.4921875))),R*(1-S)-k0e(x))
jvp|v,z|-|jvp!!(v,z)
yvp|v,z|-|yvp!!(v,z)
ivp|v,z|-|ivp!!(v,z)
kvp|v,z|-|kvp!!(v,z)
spherical_jn|n,z|-|spherical_jn!(n,z)
spherical_yn|n,z|-|spherical_yn!(n,z)
spherical_in|n,z|-|spherical_in!(n,z)
spherical_kn|n,z|-|spherical_kn!(n,z)
spherical_jn!|n,z|-|(where(eq(n,0),0,n*spherical_jn!(n-1,z))-(n+1)*spherical_jn!(n+1,z))/(2*n+1)
spherical_yn!|n,z|-|where(eq(z,0),-R,(where(eq(n,0),0,n*spherical_yn!(n-1,z))-(n+1)*spherical_yn!(n+1,z))/(2*n+1))
spherical_in!|n,z|-|(where(eq(n,0),0,n*spherical_in!(n-1,z))+(n+1)*spherical_in!(n+1,z))/(2*n+1)
spherical_kn!|n,z|-|where(eq(z,0),-R,-(where(eq(n,0),0,n*spherical_kn!(n-1,z))+(n+1)*spherical_kn!(n+1,z))/(2*n+1))
struve|v,x|-|F=struve(where(eq(v,-1),0,v-1),x);where(eq(v,-1),where(eq(x,0),0,struve(1,x)/x)-F,where(eq(x,0),where(ge(v,0),F,where(gt(v,-1),1/abs(x),where(eq(R,0),0,-R))),F-v*R/x))
modstruve|v,x|-|F=modstruve(where(eq(v,-1),0,v-1),x);where(eq(v,-1),F-where(eq(x,0),0,modstruve(1,x)/x),where(eq(x,0),where(ge(v,0),F,where(gt(v,-1),1/abs(x),where(eq(R,0),0,-R))),F-v*R/x))
ber|x|berp(x)
bei|x|beip(x)
ker|x|kerp(x)
kei|x|keip(x)
berp|x|-bei(x)-where(eq(x,0),0,R/x)
beip|x|ber(x)-where(eq(x,0),0.5,R/x)
kerp|x|-kei(x)-R/x
keip|x|ker(x)-where(eq(x,0),0,R/x)
itj0y0|x|j0(x)
itj0y0#1|x|y0(x)
it2j0y0|x|where(lt(abs(x),1),besselpoly(0.5*x,0,1),(1-j0(x))/x)
it2j0y0#1|x|-y0(x)/x
iti0k0|x|i0(x)
iti0k0#1|x|k0(x)
it2i0k0|x|S=x*x;where(lt(abs(x),0.3),0.25*x*(1+S*(0.0625+S*0.001736111111111111)),(i0(x)-1)/x)
it2i0k0#1|x|-k0(x)/x
itstruve0|x|struve(0,x)
it2struve0|x|where(eq(x,0),-0.6366197723675814,-struve(0,x)/x)
itmodstruve0|x|modstruve(0,x)
besselpoly|a,lmb,nu|where(eq(a,0)*gt(nu,0)*lt(nu,1),1/abs(a),besselpoly(a,lmb+1,nu-1)-besselpoly(a,lmb+1,nu+1))|-|-
ellipk|m|0.16666666666666666*elliprd(0,1,1-m)
ellipkm1|p|-0.16666666666666666*elliprd(0,1,p)
ellipe|m|-0.16666666666666666*elliprd(0,1-m,1)
ellipkinc|phi,m|S=sin(phi);C=cos(phi);1/sqrt(C*C+(1-m)*S*S)|S=sin(phi);C=cos(phi);K=floor(0.3183098861837907*phi+0.5);T=S*(1-2*(K-2*floor(0.5*K)));0.16666666666666666*(T*T*T*elliprd(C*C,1,C*C+(1-m)*S*S)+where(eq(K,0),0,2*K*elliprd(0,1,1-m)))
ellipeinc|phi,m|S=sin(phi);C=cos(phi);sqrt(C*C+(1-m)*S*S)|S=sin(phi);C=cos(phi);K=floor(0.3183098861837907*phi+0.5);T=S*(1-2*(K-2*floor(0.5*K)));-0.16666666666666666*(T*T*T*elliprd(C*C,C*C+(1-m)*S*S,1)+where(eq(K,0),0,2*K*elliprd(0,1-m,1)))
ellipj|u,m|ellipj#1(u,m)*ellipj#2(u,m)|H=ellipj(u,m);C=ellipj#1(u,m);N=ellipj#2(u,m);K=floor(0.3183098861837907*ellipj#3(u,m)+0.5);T=H*(1-2*(K-2*floor(0.5*K)));where(eq(m,1),-0.25*(H-u*C*C),-0.16666666666666666*C*N*(T*T*T*elliprd(C*C,1,N*N)+where(eq(K,0),0,2*K*elliprd(0,1,1-m))))
ellipj#1|u,m|-ellipj(u,m)*ellipj#2(u,m)|H=ellipj(u,m);C=ellipj#1(u,m);N=ellipj#2(u,m);K=floor(0.3183098861837907*ellipj#3(u,m)+0.5);T=H*(1-2*(K-2*floor(0.5*K)));where(eq(m,1),0.25*H*(H/C-u*C),0.16666666666666666*H*N*(T*T*T*elliprd(C*C,1,N*N)+where(eq(K,0),0,2*K*elliprd(0,1,1-m))))
ellipj#2|u,m|-m*ellipj(u,m)*ellipj#1(u,m)|H=ellipj(u,m);C=ellipj#1(u,m);N=ellipj#2(u,m);K=floor(0.3183098861837907*ellipj#3(u,m)+0.5);T=H*(1-2*(K-2*floor(0.5*K)));Q=where(eq(m,1),-0.25*(H-u*C*C),-0.16666666666666666*C*N*(T*T*T*elliprd(C*C,1,N*N)+where(eq(K,0),0,2*K*elliprd(0,1,1-m))));-0.5*H*(H+2*m*Q)/N
ellipj#3|u,m|ellipj#2(u,m)|H=ellipj(u,m);C=ellipj#1(u,m);N=ellipj#2(u,m);K=floor(0.3183098861837907*R+0.5);T=H*(1-2*(K-2*floor(0.5*K)));where(eq(m,1),-0.25*(H/C-u*C),-0.16666666666666666*N*(T*T*T*elliprd(C*C,1,N*N)+where(eq(K,0),0,2*K*elliprd(0,1,1-m))))
elliprc|x,y|where(lt(y,0),0.5*(R-1/sqrt(x))/(y-x),-0.16666666666666666*elliprd(y,y,x))|where(lt(y,0),-0.5*(R+(x*R-sqrt(x))/(y-x))/y,-0.3333333333333333*elliprd(x,y,y))
elliprf|x,y,z|-0.16666666666666666*elliprd(y,z,x)|-0.16666666666666666*elliprd(x,z,y)|-0.16666666666666666*elliprd(x,y,z)
elliprg|x,y,z|where(eq(y+z,0),0.25/sqrt(x),0.08333333333333333*(where(eq(y,0),0,y*elliprd(x,z,y))+where(eq(z,0),0,z*elliprd(x,y,z))))|where(eq(x+z,0),0.25/sqrt(y),0.08333333333333333*(where(eq(x,0),0,x*elliprd(y,z,x))+where(eq(z,0),0,z*elliprd(x,y,z))))|where(eq(x+y,0),0.25/sqrt(z),0.08333333333333333*(where(eq(x,0),0,x*elliprd(y,z,x))+where(eq(y,0),0,y*elliprd(x,z,y))))
elliprd|x,y,z|M=0.5*(x+z);D=(x-z)/(x+z);Q=D*D;W=1-y/M;where(lt(abs(D),0.1),-pow(M,-2.5)*(0.3*hyp2f1(0.5,2.5,3.5,W)+Q*(0.25*hyp2f1(0.5,4.5,5.5,W)+Q*(0.21634615384615385*hyp2f1(0.5,6.5,7.5,W)))),0.5*(R-elliprd(y,z,x))/(z-x))|M=0.5*(y+z);D=(y-z)/(y+z);Q=D*D;W=1-x/M;where(lt(abs(D),0.1),-pow(M,-2.5)*(0.3*hyp2f1(0.5,2.5,3.5,W)+Q*(0.25*hyp2f1(0.5,4.5,5.5,W)+Q*(0.21634615384615385*hyp2f1(0.5,6.5,7.5,W)))),0.5*(R-elliprd(x,z,y))/(z-y))|M=0.5*(x+z);D=(x-z)/(x+z);Q=D*D;W=1-y/M;X=where(lt(abs(D),0.1),-pow(M,-2.5)*(0.3*hyp2f1(0.5,2.5,3.5,W)+Q*(0.25*hyp2f1(0.5,4.5,5.5,W)+Q*(0.21634615384615385*hyp2f1(0.5,6.5,7.5,W)))),0.5*(R-elliprd(y,z,x))/(z-x));N=0.5*(y+z);E=(y-z)/(y+z);P=E*E;V=1-x/N;Y=where(lt(abs(E),0.1),-pow(N,-2.5)*(0.3*hyp2f1(0.5,2.5,3.5,V)+P*(0.25*hyp2f1(0.5,4.5,5.5,V)+P*(0.21634615384615385*hyp2f1(0.5,6.5,7.5,V)))),0.5*(R-elliprd(x,z,y))/(z-y));-(1.5*R+where(eq(x,0),0,x*X)+where(eq(y,0),0,y*Y))/z
hyp0f1|v,z|-|hyp0f1(v+1,z)/v
hyp1f1|a,b,x|-|-|where(eq(a,0),0,a/b*hyp1f1(a+1,b+1,x))
hyp2f1|a,b,c,z|-|-|-|where(eq(a,0)+eq(b,0),0,a*b/c*hyp2f1(a+1,b+1,c+1,z))
hyperu|a,b,x|-|-|where(eq(a,0),0,-a*hyperu(a+1,b+1,x))
wright_bessel|a,b,x|-|-|wright_bessel(a,a+b,x)
log_wright_bessel|a,b,x|-|-|exp(log_wright_bessel(a,a+b,x)-R)
eval_legendre|n,x|-|N=where(lt(n,0),-n-1,n);0.5*(N+1)*eval_jacobi(N-1,1,1,x)
eval_sh_legendre|n,x|-|N=where(lt(n,0),-n-1,n);(N+1)*eval_jacobi(N-1,1,1,2*x-1)
eval_chebyt|n,x|-|where(eq(n,0),0,n*eval_chebyu(n-1,x))
eval_chebyc|n,x|-|where(eq(n,0),0,n*eval_chebyu(n-1,0.5*x))
eval_sh_chebyt|n,x|-|where(eq(n,0),0,2*n*eval_chebyu(n-1,2*x-1))
eval_chebyu|n,x|-|N=where(lt(n,-1),-n-2,n);where(lt(n,-1),-2,2)*eval_gegenbauer(N-1,2,x)
eval_chebys|n,x|-|N=where(lt(n,-1),-n-2,n);where(lt(n,-1),-1,1)*eval_gegenbauer(N-1,2,0.5*x)
eval_sh_chebyu|n,x|-|N=where(lt(n,-1),-n-2,n);where(lt(n,-1),-4,4)*eval_gegenbauer(N-1,2,2*x-1)
eval_jacobi|n,alpha,beta,x|-|eval_jacobi!alpha(n,alpha,beta,x)|eval_jacobi!beta(n,alpha,beta,x)|where(eq(n,0),0,0.5*(n+alpha+beta+1)*eval_jacobi(n-1,alpha+1,beta+1,x))
eval_sh_jacobi|n,p,q,x|-|eval_sh_jacobi!p(n,p,q,x)|eval_sh_jacobi!q(n,p,q,x)|where(eq(n,0),0,(n+p)*eval_jacobi(n-1,p-q+1,q,2*x-1)/binom(2*n+p-1,n))
eval_gegenbauer|n,alpha,x|-|eval_gegenbauer!alpha(n,alpha,x)|where(eq(n,0),0,2*alpha*eval_gegenbauer(n-1,alpha+1,x))
eval_laguerre|n,x|-|where(eq(n,0),0,-eval_genlaguerre(n-1,1,x))
eval_genlaguerre|n,alpha,x|-|eval_genlaguerre!alpha(n,alpha,x)|where(eq(n,0),0,-eval_genlaguerre(n-1,alpha+1,x))
assoc_laguerre|x,n,k:0|where(eq(n,0),0,-eval_genlaguerre(n-1,k+1,x))|-|eval_genlaguerre!alpha(n,k,x)
eval_hermite|n,x|-|where(eq(n,0),0,2*n*eval_hermite(n-1,x))
eval_hermitenorm|n,x|-|where(eq(n,0),0,n*eval_hermitenorm(n-1,x))
lpmv|m,v,x|-|-|T=(1-x)*(1+x);K=v*(v+1);W=where(lt(v,-0.5),-v-1,v);S=x*where(gt(x,0),1,1-2*(v-2*floor(0.5*v)));Q=-0.5*(lpmv(m+1,v,x)-(v+m)*(v-m+1)*lpmv(m-1,v,x))/sqrt(T);where(eq(W,floor(W))*gt(abs(m),W),0,where(eq(T,0),where(eq(m,0),0.5*K*x*R,where(eq(m,2),-0.25*S*K*(K-2),where(eq(m,-2),-0.25*S,where(eq(abs(m),1),Q,0)))),Q))
betainc|a,b,x|-|-|where(eq(a,0)+eq(b,0)+gt(a,3e38)+gt(b,3e38),0,beta.pdf(x,a,b))
betaincc|a,b,x|-|-|where(eq(a,0)+eq(b,0)+gt(a,3e38)+gt(b,3e38),0,-beta.pdf(x,a,b))
betaincinv|a,b,y|-|-|1/beta.pdf(R,a,b)
betainccinv|a,b,y|-|-|-1/beta.pdf(R,a,b)
gammainc|a,x|-|where(eq(a,0)+gt(a,3e38),0,gamma.pdf(x,a))
gammaincc|a,x|-|where(eq(a,0)+gt(a,3e38),0,-gamma.pdf(x,a))
gammaincinv|a,y|-|1/gamma.pdf(R,a)
gammainccinv|a,y|-|-1/gamma.pdf(R,a)
stdtr|df,t|-|t.pdf(t,df)
stdtrit|df,p|-|1/t.pdf(R,df)
chdtr|v,x|-|where(eq(v,0)+gt(v,3e38),0,chi2.pdf(x,v))
chdtrc|v,x|-|where(eq(v,0)+gt(v,3e38),0,-chi2.pdf(x,v))
chdtri|v,p|-|-1/chi2.pdf(R,v)
fdtr|dfn,dfd,x|-|-|f.pdf(x,where(gt(dfn,1e15),1e15,dfn),where(gt(dfd,1e15),1e15,dfd))
fdtrc|dfn,dfd,x|-|-|-f.pdf(x,where(gt(dfn,1e15),1e15,dfn),where(gt(dfd,1e15),1e15,dfd))
fdtri|dfn,dfd,p|-|-|1/f.pdf(R,dfn,dfd)
gdtr|a,b,x|where(eq(x,0)+eq(b,0)+gt(b,3e38),0,x*gamma.pdf(a*x,b))|-|where(eq(a,0)+eq(b,0)+gt(b,3e38),0,a*gamma.pdf(a*x,b))
gdtrc|a,b,x|where(eq(x,0)+eq(b,0)+gt(b,3e38),0,-x*gamma.pdf(a*x,b))|-|where(eq(a,0)+eq(b,0)+gt(b,3e38),0,-a*gamma.pdf(a*x,b))
gdtria|p,b,x|1/(x*gamma.pdf(R*x,b))|-|-R/x
gdtrix|a,b,p|-R/a|-|1/(a*gamma.pdf(a*R,b))
bdtr|k,n,p|-|-|where(ge(floor(k),floor(n)),0,-beta.pdf(p,floor(k)+1,floor(n)-floor(k)))
bdtrc|k,n,p|-|-|where(ge(floor(k),floor(n))+lt(k,0),0,beta.pdf(p,floor(k)+1,floor(n)-floor(k)))
bdtri|k,n,y|-|-|-1/beta.pdf(R,floor(k)+1,floor(n)-floor(k))
nbdtr|k,n,p|-|-|beta.pdf(p,floor(n),floor(k)+1)
nbdtrc|k,n,p|-|-|-beta.pdf(p,floor(n),floor(k)+1)
nbdtri|k,n,y|-|-|1/beta.pdf(R,floor(n),floor(k)+1)
pdtr|k,m|-|-gamma.pdf(m,floor(k)+1)
pdtrc|k,m|-|gamma.pdf(m,floor(k)+1)
pdtri|k,y|-|-1/gamma.pdf(R,floor(k)+1)
kolmogorov|y|-kstwobign.pdf(y)
kolmogi|p|-1/kstwobign.pdf(R)
smirnov|n,d|-|-ksone.pdf(d,n)
smirnovi|n,p|-|-1/ksone.pdf(R,n)
nrdtrimn|p,std,x|Q=ndtri(p);-2.5066282746310002*std*exp(0.5*Q*Q)|-ndtri(p)|1
nrdtrisd|mn,p,x|-1/ndtri(p)|Q=ndtri(p);-2.5066282746310002*R/Q*exp(0.5*Q*Q)|1/ndtri(p)
chndtr|x,df,nc|ncx2.pdf(x,df,nc)|-|-ncx2.pdf(x,df+2,nc)
chndtrix|p,df,nc|1/ncx2.pdf(R,df,nc)|-|where(eq(R,0),0,ncx2.pdf(R,df+2,nc)/ncx2.pdf(R,df,nc))
chndtrinc|x,df,p|ncx2.pdf(x,df,R)/ncx2.pdf(x,df+2,R)|-|-1/ncx2.pdf(x,df+2,R)
nctdtr|df,nc,t|-|B=gt(df,2);C=poch(where(B,0.5*(df-1),0.5*df),0.5);S=nct.pdf(t*sqrt(where(B,1-1/df,1+1/df)),where(B,df-1,df+1),nc);-where(B,where(gt(df,1e8),1,sqrt(0.5*(df-1))/C)*S,(1+t*t/df)*sqrt(2*(df+1))/df*C*S-t*nc/df*nct.pdf(t,df,nc))|nct.pdf(t,df,nc)
nctdtrit|df,nc,p|-|B=gt(df,2);C=poch(where(B,0.5*(df-1),0.5*df),0.5);S=nct.pdf(R*sqrt(where(B,1-1/df,1+1/df)),where(B,df-1,df+1),nc);F=nct.pdf(R,df,nc);where(B,where(gt(df,1e8),1,sqrt(0.5*(df-1))/C)*S,(1+R*R/df)*sqrt(2*(df+1))/df*C*S-R*nc/df*F)/F|1/nct.pdf(R,df,nc)
nctdtrinc|df,p,t|-|B=gt(df,2);C=poch(where(B,0.5*(df-1),0.5*df),0.5);S=nct.pdf(t*sqrt(where(B,1-1/df,1+1/df)),where(B,df-1,df+1),R);-1/where(B,where(gt(df,1e8),1,sqrt(0.5*(df-1))/C)*S,(1+t*t/df)*sqrt(2*(df+1))/df*C*S-t*R/df*nct.pdf(t,df,R))|B=gt(df,2);C=poch(where(B,0.5*(df-1),0.5*df),0.5);S=nct.pdf(t*sqrt(where(B,1-1/df,1+1/df)),where(B,df-1,df+1),R);F=nct.pdf(t,df,R);F/where(B,where(gt(df,1e8),1,sqrt(0.5*(df-1))/C)*S,(1+t*t/df)*sqrt(2*(df+1))/df*C*S-t*R/df*F)
ncfdtr|dfn,dfd,nc,f|-|-|B=gt(dfd,4);S=ncf.pdf(f*dfn/(dfn+2)*where(B,1-2/dfd,1),dfn+2,where(B,dfd-2,dfd),nc)/(dfn+2);-where(B,S,(1+dfn*f/dfd)*S-f/dfd*ncf.pdf(f,dfn,dfd,nc))|ncf.pdf(f,dfn,dfd,nc)
ncfdtri|dfn,dfd,nc,p|-|-|B=gt(dfd,4);S=ncf.pdf(R*dfn/(dfn+2)*where(B,1-2/dfd,1),dfn+2,where(B,dfd-2,dfd),nc)/(dfn+2);F=ncf.pdf(R,dfn,dfd,nc);where(eq(R,0),0,where(B,S,(1+dfn*R/dfd)*S-R/dfd*F)/F)|1/ncf.pdf(R,dfn,dfd,nc)
ncfdtrinc|dfn,dfd,p,f|-|-|B=gt(dfd,4);S=ncf.pdf(f*dfn/(dfn+2)*where(B,1-2/dfd,1),dfn+2,where(B,dfd-2,dfd),R)/(dfn+2);-1/where(B,S,(1+dfn*f/dfd)*S-f/dfd*ncf.pdf(f,dfn,dfd,R))|B=gt(dfd,4);S=ncf.pdf(f*dfn/(dfn+2)*where(B,1-2/dfd,1),dfn+2,where(B,dfd-2,dfd),R)/(dfn+2);F=ncf.pdf(f,dfn,dfd,R);F/where(B,S,(1+dfn*f/dfd)*S-f/dfd*F)
tklmbda|x,lmbda|tukeylambda.pdf(x,lmbda)|F=tukeylambda.pdf(x,lmbda);Q=tukeylambda.sf(x,lmbda);P=log(R);L=log(Q);where(eq(F,0),0,-F*(where(eq(R,0),1/(lmbda*lmbda),0.5*P*P*hyp1f1(2,3,lmbda*P))-where(eq(Q,0),1/(lmbda*lmbda),0.5*L*L*hyp1f1(2,3,lmbda*L))))
mathieu_a|m,q|-|-
mathieu_b|m,q|-|-
mathieu_cem|m,q,x|-|-|0.017453292519943295*mathieu_cem#1(m,q,x)
mathieu_cem#1|m,q,x|-|-|-0.017453292519943295*(mathieu_a(m,q)-2*q*cosdg(2*x))*mathieu_cem(m,q,x)
mathieu_sem|m,q,x|-|-|0.017453292519943295*mathieu_sem#1(m,q,x)
mathieu_sem#1|m,q,x|-|-|-0.017453292519943295*(mathieu_b(m,q)-2*q*cosdg(2*x))*mathieu_sem(m,q,x)
mathieu_modcem1|m,q,x|-|-|mathieu_modcem1#1(m,q,x)
mathieu_modcem1#1|m,q,x|-|-|(mathieu_a(m,q)-q*(exp(2*x)+exp(-2*x)))*mathieu_modcem1(m,q,x)
mathieu_modcem2|m,q,x|-|-|mathieu_modcem2#1(m,q,x)
mathieu_modcem2#1|m,q,x|-|-|(mathieu_a(m,q)-q*(exp(2*x)+exp(-2*x)))*mathieu_modcem2(m,q,x)
mathieu_modsem1|m,q,x|-|-|mathieu_modsem1#1(m,q,x)
mathieu_modsem1#1|m,q,x|-|-|(mathieu_b(m,q)-q*(exp(2*x)+exp(-2*x)))*mathieu_modsem1(m,q,x)
mathieu_modsem2|m,q,x|-|-|mathieu_modsem2#1(m,q,x)
mathieu_modsem2#1|m,q,x|-|-|(mathieu_b(m,q)-q*(exp(2*x)+exp(-2*x)))*mathieu_modsem2(m,q,x)
pro_cv|m,n,c|-|-|-
obl_cv|m,n,c|-|-|-
pro_ang1|m,n,c,x|-|-|-|pro_ang1#1(m,n,c,x)
pro_ang1#1|m,n,c,x|-|-|-|(2*x*R-(pro_cv(m,n,c)-c*c*x*x-m*m/(1-x*x))*pro_ang1(m,n,c,x))/(1-x*x)
obl_ang1|m,n,c,x|-|-|-|obl_ang1#1(m,n,c,x)
obl_ang1#1|m,n,c,x|-|-|-|(2*x*R-(obl_cv(m,n,c)+c*c*x*x-m*m/(1-x*x))*obl_ang1(m,n,c,x))/(1-x*x)
pro_rad1|m,n,c,x|-|-|-|pro_rad1#1(m,n,c,x)
pro_rad1#1|m,n,c,x|-|-|-|((pro_cv(m,n,c)-c*c*x*x+m*m/(x*x-1))*pro_rad1(m,n,c,x)-2*x*R)/(x*x-1)
pro_rad2|m,n,c,x|-|-|-|pro_rad2#1(m,n,c,x)
pro_rad2#1|m,n,c,x|-|-|-|((pro_cv(m,n,c)-c*c*x*x+m*m/(x*x-1))*pro_rad2(m,n,c,x)-2*x*R)/(x*x-1)
obl_rad1|m,n,c,x|-|-|-|obl_rad1#1(m,n,c,x)
obl_rad1#1|m,n,c,x|-|-|-|((obl_cv(m,n,c)-c*c*x*x-m*m/(x*x+1))*obl_rad1(m,n,c,x)-2*x*R)/(x*x+1)
obl_rad2|m,n,c,x|-|-|-|obl_rad2#1(m,n,c,x)
obl_rad2#1|m,n,c,x|-|-|-|((obl_cv(m,n,c)-c*c*x*x-m*m/(x*x+1))*obl_rad2(m,n,c,x)-2*x*R)/(x*x+1)
pro_ang1_cv|m,n,c,cv,x|-|-|-|-|pro_ang1_cv#1(m,n,c,cv,x)
pro_ang1_cv#1|m,n,c,cv,x|-|-|-|-|(2*x*R-(cv-c*c*x*x-m*m/(1-x*x))*pro_ang1_cv(m,n,c,cv,x))/(1-x*x)
obl_ang1_cv|m,n,c,cv,x|-|-|-|-|obl_ang1_cv#1(m,n,c,cv,x)
obl_ang1_cv#1|m,n,c,cv,x|-|-|-|-|(2*x*R-(cv+c*c*x*x-m*m/(1-x*x))*obl_ang1_cv(m,n,c,cv,x))/(1-x*x)
pro_rad1_cv|m,n,c,cv,x|-|-|-|-|pro_rad1_cv#1(m,n,c,cv,x)
pro_rad1_cv#1|m,n,c,cv,x|-|-|-|-|((cv-c*c*x*x+m*m/(x*x-1))*pro_rad1_cv(m,n,c,cv,x)-2*x*R)/(x*x-1)
pro_rad2_cv|m,n,c,cv,x|-|-|-|-|pro_rad2_cv#1(m,n,c,cv,x)
pro_rad2_cv#1|m,n,c,cv,x|-|-|-|-|((cv-c*c*x*x+m*m/(x*x-1))*pro_rad2_cv(m,n,c,cv,x)-2*x*R)/(x*x-1)
obl_rad1_cv|m,n,c,cv,x|-|-|-|-|obl_rad1_cv#1(m,n,c,cv,x)
obl_rad1_cv#1|m,n,c,cv,x|-|-|-|-|((cv-c*c*x*x-m*m/(x*x+1))*obl_rad1_cv(m,n,c,cv,x)-2*x*R)/(x*x+1)
obl_rad2_cv|m,n,c,cv,x|-|-|-|-|obl_rad2_cv#1(m,n,c,cv,x)
obl_rad2_cv#1|m,n,c,cv,x|-|-|-|-|((cv-c*c*x*x-m*m/(x*x+1))*obl_rad2_cv(m,n,c,cv,x)-2*x*R)/(x*x+1)
pbdv|v,x|-|pbdv#1(v,x)
pbdv#1|v,x|-|(0.25*x*x-v-0.5)*pbdv(v,x)
pbvv|v,x|-|pbvv#1(v,x)
pbvv#1|v,x|-|(0.25*x*x-v-0.5)*pbvv(v,x)
pbwa|a,x|-|pbwa#1(a,x)
pbwa#1|a,x|-|(a-0.25*x*x)*pbwa(a,x)
softmax|x|G
log_softmax|x|G
"""

comptime SPECIAL_GUARDS: StaticString = """
xlogy.x|eq(x,0)*lt(y,0)|x is 0 and y is below 0, where the function has no value at any other x
xlog1py.x|eq(x,0)*lt(y,-1)|x is 0 and y is below -1, where the function has no value at any other x
powm1.y|lt(x,0)|x is below 0, where x**y is a real number at whole numbers y alone
poch.m|le(z,0)*eq(z,floor(z))*le(z+m,0)*eq(m,floor(m))|z and z + m are whole numbers not above 0, and the function is 0 at every m beside this one
beta.a|gt(a,0)*eq(a,floor(a))*le(b,0)*eq(b,floor(b))*le(a+b,0)|b and a + b are whole numbers not above 0, and the function is infinite at every a beside this one
beta.b|gt(b,0)*eq(b,floor(b))*le(a,0)*eq(a,floor(a))*le(a+b,0)|a and a + b are whole numbers not above 0, and the function is infinite at every b beside this one
betaln.a|gt(a,0)*eq(a,floor(a))*le(b,0)*eq(b,floor(b))*le(a+b,0)|b and a + b are whole numbers not above 0, and the function is infinite at every a beside this one
betaln.b|gt(b,0)*eq(b,floor(b))*le(a,0)*eq(a,floor(a))*le(a+b,0)|a and a + b are whole numbers not above 0, and the function is infinite at every b beside this one
eval_jacobi.alpha|1-eq(n,floor(n))*gt(alpha,-1)*gt(beta,-1)|the derivative in alpha is served at whole degrees n and at alpha and beta above -1
eval_jacobi.beta|1-eq(n,floor(n))*gt(alpha,-1)*gt(beta,-1)|the derivative in beta is served at whole degrees n and at alpha and beta above -1
eval_sh_jacobi.p|1-eq(n,floor(n))*gt(p-q,-1)*gt(q,0)|the derivative in p is served at whole degrees n, at p - q above -1 and at q above 0
eval_sh_jacobi.q|1-eq(n,floor(n))*gt(p-q,-1)*gt(q,0)|the derivative in q is served at whole degrees n, at p - q above -1 and at q above 0
eval_gegenbauer.alpha|1-eq(n,floor(n))|the derivative in alpha is served at whole degrees n
eval_genlaguerre.alpha|1-eq(n,floor(n))*gt(alpha,-1)|the derivative in alpha is served at whole degrees n and at alpha above -1
assoc_laguerre.k|1-eq(n,floor(n))*gt(k,-1)|the derivative in k is served at whole degrees n and at k above -1
"""
