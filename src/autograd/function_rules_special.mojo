# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DERIVATIVES OF THE ELEMENTWISE SPECIAL FUNCTIONS (lane w881, 2026-12-25; docs/plans/SCIENTIFIC_COMPOSITION.md
part (d) T4, group r1). One table: a row a function (and one a further output, `airy#1`), each argument's partial
derivative written as an expression (autograd/function_rules_expr.mojo THE EXPRESSIONS) of the function's own
arguments and its answer R. The one rule that reads it is `fn_special_programs` there: the gradient of an argument is
the incoming gradient times its expression, summed over the axes the argument was broadcast along.

  name[,another name of the same function][#output] | its arrays in order (`k:0`: 0 when not given) | a derivative each

"-": this argument has no derivative here. A backward that needs one is refused in words naming the function; the
argument given as data (a tensor that requires no gradient) is served. A row of "-" only is a function the
expressions call.

WHICH FUNCTIONS HAVE NO ROW, AND WHY (every function of core/schema/functions/special*.json was read):
  - a complex answer: wofz, voigt_profile (its derivative is the imaginary part of wofz of a complex argument),
    hankel1, hankel1e, hankel2, hankel2e, h1vp, h2vp, kelvin, lambertw, modfresnelp, modfresnelm, sph_harm_y;
    and any function given a complex argument (the rules are real derivatives: `fn_special_programs`)
  - no closed derivative in any argument: zetac, stdtridf, bdtrik, bdtrin, btdtria, btdtrib, fdtridfd, gdtrib, nbdtrik,
    nbdtrin, pdtrik, chdtriv, chndtridf, nctdtridf, nctdtrinc, ncfdtridfn, ncfdtridfd, ncfdtrinc (inverses in an
    order), mathieu_a, mathieu_b, pro_cv, obl_cv (characteristic values)
  - elliprd, elliprj: the derivative divides by the difference of two arguments, 0 / 0 where they are equal
  - multigammaln: the number of terms of its derivative is the argument d, a value and not a shape
  - legendre_p, assoc_legendre_p, sph_legendre_p: their own diff_n answers the derivatives
  - functions of whole numbers (factorial2, factorialk, stirling2, bernoulli, euler) and those that answer tables,
    zeros, nodes or coefficients (the *_zeros, roots_*, *_seq, *_all, *_coef functions, lqn, lqmn, lmbda, riccati_*,
    ellip_*): not elementwise functions of a real argument
In a row with derivatives, "-" stands beside the orders and shape parameters (the order of a Bessel function, the shapes of an
incomplete gamma or beta function, the degree of a polynomial): their derivatives have no closed form in the library's
functions.

NUMERICS. float32, the session's width. Where a closed form subtracts nearly equal numbers the expression changes to
its series (the thresholds and the terms: ~/mojolearn-evidence/w881/constants.tsv), by the element's value, the same
on every vendor. Constants: 1.1283791670955126 = 2 / sqrt(pi); 0.8862269254527580 = sqrt(pi) / 2; 0.3989422804014327 =
1 / sqrt(2 pi); 2.5066282746310002 = sqrt(2 pi); 0.9189385332046727 = log(2 pi) / 2; 0.017453292519943295 = pi / 180.
State: none; no code but the table."""

comptime SPECIAL_RULES: StaticString = """
erf|z|1.1283791670955126*exp(-z*z)
erfc|x|-1.1283791670955126*exp(-x*x)
erfcx|x|S=1/(x*x);where(gt(x,7),1.1283791670955126*S*(-0.5+S*(0.75+S*(-1.875+S*(6.5625-S*29.53125)))),2*x*R-1.1283791670955126)
erfi|z|1.1283791670955126*exp(z*z)
dawsn|x|S=1/(x*x);where(gt(abs(x),7),-S*(0.5+S*(0.75+S*(1.875+S*(6.5625+S*29.53125)))),1-2*x*R)
erfinv|y|0.886226925452758*exp(R*R)
erfcinv|y|-0.886226925452758*exp(R*R)
ndtr|x|0.3989422804014327*exp(-0.5*x*x)
log_ndtr|x|exp(-0.5*x*x-0.9189385332046727-R)
ndtri|y|2.5066282746310002*exp(0.5*R*R)
ndtri_exp|y|exp(y+0.5*R*R+0.9189385332046727)
owens_t|h,a|-0.19947114020071635*exp(-0.5*h*h)*erf(0.7071067811865476*a*h)|0.15915494309189535*exp(-0.5*h*h*(1+a*a))/(1+a*a)
fresnel|z|sin(1.5707963267948966*z*z)
fresnel#1|z|cos(1.5707963267948966*z*z)
gammaln|x|digamma(x)
loggamma|z|digamma(z)
gamma|z|R*digamma(z)
rgamma|z|where(le(z,0)*eq(R,0),cos(3.141592653589793*z)*gamma(1-z),-R*digamma(z))
digamma,psi|z|polygamma(1,z)
polygamma|n,x|-|polygamma(n+1,x)
gammasgn|x|0
beta|a,b|R*(digamma(a)-digamma(a+b))|R*(digamma(b)-digamma(a+b))
betaln|a,b|digamma(a)-digamma(a+b)|digamma(b)-digamma(a+b)
poch|z,m|R*(digamma(z+m)-digamma(z))|R*digamma(z+m)
binom|x,y|R*(digamma(x+1)-digamma(x-y+1))|R*(digamma(x-y+1)-digamma(y+1))
comb|N,k|where(eq(R,0),0,R*(digamma(N+1)-digamma(N-k+1)))|where(eq(R,0),0,R*(digamma(N-k+1)-digamma(k+1)))
perm|N,k|where(eq(R,0),0,R*(digamma(N+1)-digamma(N-k+1)))|where(eq(R,0),0,R*digamma(N-k+1))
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
exprel|x|where(lt(abs(x),0.3),0.5+x*(0.3333333333333333+x*(0.125+x*(0.03333333333333333+x*(0.006944444444444444+x*0.0011904761904761906)))),(exp(x)-R)/x)
cbrt|x|1/(3*R*R)
powm1|x,y|y*pow(x,y-1)|where(eq(x,0),0,(R+1)*log(x))
sinc|x|S=x*x;where(lt(abs(x),0.1),-3.289868133696453*x*(1-S*(0.9869604401089358-S*0.347889610835723)),(cos(3.141592653589793*x)-R)/x)
diric|x,n|S=sin(0.5*x);where(eq(S,0),0,0.5*(cos(0.5*n*x)-R*cos(0.5*x))/S)|-
sindg|x|0.017453292519943295*cosdg(x)
cosdg|x|-0.017453292519943295*sindg(x)
tandg|x|0.017453292519943295*(1+R*R)
cotdg|x|-0.017453292519943295*(1+R*R)
radian|d,m,s|0.017453292519943295|0.0002908882086657216|0.00000484813681109536
xlogy|x,y|where(eq(x,0)*le(y,0),0,log(y))|where(eq(x,0),0,x/y)
xlog1py|x,y|where(eq(x,0)*le(y,-1),0,log1p(y))|where(eq(x,0),0,x/(1+y))
entr|x|where(lt(x,0),0,-log(x)-1)
rel_entr|x,y|log(x/y)+1|-x/y
kl_div|x,y|log(x/y)|1-x/y
huber|delta,r|where(le(abs(r),delta),0,abs(r)-delta)|where(le(abs(r),delta),r,delta*sign(r))
pseudo_huber|delta,r|V=r/delta;S=sqrt(1+V*V);where(eq(delta,0),abs(r),delta*V*V/S*(V/(S+1))*(V/(S+1)))|V=r/delta;where(eq(delta,0),0,r/sqrt(1+V*V))
boxcox|x,lmbda|pow(x,lmbda-1)|L=log(x);U=lmbda*L;L*L*where(lt(abs(U),0.3),0.5+U*(0.3333333333333333+U*(0.125+U*(0.03333333333333333+U*(0.006944444444444444+U*0.0011904761904761906)))),(U*exp(U)-expm1(U))/(U*U))
boxcox1p|x,lmbda|exp((lmbda-1)*log1p(x))|L=log1p(x);U=lmbda*L;L*L*where(lt(abs(U),0.3),0.5+U*(0.3333333333333333+U*(0.125+U*(0.03333333333333333+U*(0.006944444444444444+U*0.0011904761904761906)))),(U*exp(U)-expm1(U))/(U*U))
inv_boxcox|y,lmbda|R/(1+lmbda*y)|V=lmbda*y;R*y*y*where(lt(abs(V),0.1),-0.5+V*(0.6666666666666666-V*(0.75-V*(0.8-V*(0.8333333333333334-V*(0.8571428571428571-V*0.875))))),(V/(1+V)-log1p(V))/(V*V))
inv_boxcox1p|y,lmbda|(R+1)/(1+lmbda*y)|V=lmbda*y;(R+1)*y*y*where(lt(abs(V),0.1),-0.5+V*(0.6666666666666666-V*(0.75-V*(0.8-V*(0.8333333333333334-V*(0.8571428571428571-V*0.875))))),(V/(1+V)-log1p(V))/(V*V))
wrightomega|z|R/(1+R)
agm|a,b|T=(a-b)/(a+b);Q=b/a;U=1-Q*Q;where(lt(abs(T),0.02),0.5-T*(0.25-T*(0.125-T*0.15625)),(R-R*(ellipe(U)/ellipk(U)-Q*Q)/U)/a)|T=(a-b)/(a+b);Q=b/a;U=1-Q*Q;where(lt(abs(T),0.02),0.5+T*(0.25+T*(0.125+T*0.15625)),R*(ellipe(U)/ellipk(U)-Q*Q)/(b*U))
expi|x|exp(x)/x
exp1|z|-exp(-z)/z
expn|n,x|-|where(eq(n,0),-exp(-x)*(1+x)/(x*x),-expn(n-1,x))
shichi|x|0.5*(exprel(x)+exprel(-x))
shichi#1|x|0.5*(exp(x)+exp(-x))/x
sici|x|where(eq(x,0),1,sin(x)/x)
sici#1|x|cos(x)/x
spence|z|where(eq(z,1),-1,log1p(z-1)/(1-z))
airy|z|airy#1(z)
airy#1|z|z*airy(z)
airy#2|z|airy#3(z)
airy#3|z|z*airy#2(z)
airye|z|airye#1(z)+sqrt(z)*R
airye#1|z|z*airye(z)+sqrt(z)*R
airye#2|z|airye#3(z)-where(gt(z,0),sqrt(z),0)*R
airye#3|z|z*airye#2(z)-where(gt(z,0),sqrt(z),0)*R
itairy|x|airy(x)
itairy#1|x|airy#2(x)
itairy#2|x|airy(-x)
itairy#3|x|airy#2(-x)
jv,jn,jve|v,z|-|0.5*(jv(v-1,z)-jv(v+1,z))
yv,yve|v,z|-|0.5*(yv(v-1,z)-yv(v+1,z))
yn|n,x|-|0.5*(yv(n-1,x)-yv(n+1,x))
iv|v,z|-|0.5*(iv(v-1,z)+iv(v+1,z))
ive|v,z|-|0.5*(ive(v-1,z)+ive(v+1,z))-sign(z)*R
kv|v,z|-|-0.5*(kv(v-1,z)+kv(v+1,z))
kve|v,z|-|R-0.5*(kve(v-1,z)+kve(v+1,z))
kn|n,x|-|-0.5*(kv(n-1,x)+kv(n+1,x))
j0|x|-j1(x)
j1|x|0.5*(j0(x)-jv(2,x))
y0|x|-y1(x)
y1|x|y0(x)-R/x
i0|x|i1(x)
i0e|x|i1e(x)-sign(x)*R
i1|x|0.5*(i0(x)+iv(2,x))
i1e|x|0.5*(i0e(x)+ive(2,x))-sign(x)*R
k0|x|-k1(x)
k1|x|-k0(x)-R/x
k0e|x|R-k1e(x)
k1e|x|R*(1-1/x)-k0e(x)
jvp|v,z|-|jvp!!(v,z)
yvp|v,z|-|yvp!!(v,z)
ivp|v,z|-|ivp!!(v,z)
kvp|v,z|-|kvp!!(v,z)
spherical_jn|n,z|-|spherical_jn!(n,z)
spherical_yn|n,z|-|spherical_yn!(n,z)
spherical_in|n,z|-|spherical_in!(n,z)
spherical_kn|n,z|-|spherical_kn!(n,z)
spherical_jn!|n,z|-|-2*R/z-(1-n*(n+1)/(z*z))*spherical_jn(n,z)
spherical_yn!|n,z|-|-2*R/z-(1-n*(n+1)/(z*z))*spherical_yn(n,z)
spherical_in!|n,z|-|-2*R/z+(1+n*(n+1)/(z*z))*spherical_in(n,z)
spherical_kn!|n,z|-|-2*R/z+(1+n*(n+1)/(z*z))*spherical_kn(n,z)
struve|v,x|-|struve(v-1,x)-where(eq(v*R,0),0,v*R/x)
modstruve|v,x|-|modstruve(v-1,x)-where(eq(v*R,0),0,v*R/x)
ber|x|berp(x)
bei|x|beip(x)
ker|x|kerp(x)
kei|x|keip(x)
berp|x|-bei(x)-where(eq(x,0),0,R/x)
beip|x|ber(x)-where(eq(x,0),0.5,R/x)
kerp|x|-kei(x)-R/x
keip|x|ker(x)-R/x
itj0y0|x|j0(x)
itj0y0#1|x|y0(x)
it2j0y0|x|S=x*x;where(lt(abs(x),0.3),0.25*x*(1-S*(0.0625-S*0.001736111111111111)),(1-j0(x))/x)
it2j0y0#1|x|-y0(x)/x
iti0k0|x|i0(x)
iti0k0#1|x|k0(x)
it2i0k0|x|S=x*x;where(lt(abs(x),0.3),0.25*x*(1+S*(0.0625+S*0.001736111111111111)),(i0(x)-1)/x)
it2i0k0#1|x|-k0(x)/x
itstruve0|x|struve(0,x)
it2struve0|x|where(eq(x,0),-0.6366197723675814,-struve(0,x)/x)
itmodstruve0|x|modstruve(0,x)
besselpoly|a,lmb,nu|where(eq(a,0),where(eq(nu,1),1/(lmb+2),0),(jv(nu,2*a)-(lmb+1)*R)/a)|-|-
ellipk|m|where(lt(abs(m),0.1),1.5707963267948966*(0.25+m*(0.28125+m*(0.29296875+m*(0.299072265625+m*(0.3028106689453125+m*0.3053340911865234))))),0.5*(ellipe(m)/(1-m)-R)/m)
ellipkm1|p|M=1-p;-where(lt(abs(M),0.1),1.5707963267948966*(0.25+M*(0.28125+M*(0.29296875+M*(0.299072265625+M*(0.3028106689453125+M*0.3053340911865234))))),0.5*(ellipe(M)/p-R)/M)
ellipe|m|where(lt(abs(m),0.1),-1.5707963267948966*(0.25+m*(0.09375+m*(0.05859375+m*(0.042724609375+m*(0.0336456298828125+m*0.02775764465332031))))),0.5*(R-ellipk(m))/m)
ellipkinc|phi,m|S=sin(phi);1/sqrt(1-m*S*S)|S=sin(phi);Q=S*cos(phi);where(lt(abs(m),0.003),0.25*(phi-Q)+0.75*m*(0.375*phi-0.5*Q+0.125*Q*(1-2*S*S)),0.5*((ellipeinc(phi,m)/(1-m)-R)/m-Q/((1-m)*sqrt(1-m*S*S))))
ellipeinc|phi,m|S=sin(phi);sqrt(1-m*S*S)|S=sin(phi);Q=S*cos(phi);where(lt(abs(m),0.003),-0.25*(phi-Q)-0.25*m*(0.375*phi-0.5*Q+0.125*Q*(1-2*S*S)),0.5*(R-ellipkinc(phi,m))/m)
ellipj|u,m|ellipj#1(u,m)*ellipj#2(u,m)|H=ellipj(u,m);C=ellipj#1(u,m);N=ellipj#2(u,m);C*where(eq(m,0),-0.25*(u-H*C),where(eq(m,1),-0.25*(H/C-u*C),0.5*N/(m*(1-m))*((1-m)*u-ellipeinc(ellipj#3(u,m),m)+m*H*C/N)))
ellipj#1|u,m|-ellipj(u,m)*ellipj#2(u,m)|H=ellipj(u,m);C=ellipj#1(u,m);N=ellipj#2(u,m);-H*where(eq(m,0),-0.25*(u-H*C),where(eq(m,1),-0.25*(H/C-u*C),0.5*N/(m*(1-m))*((1-m)*u-ellipeinc(ellipj#3(u,m),m)+m*H*C/N)))
ellipj#2|u,m|-m*ellipj(u,m)*ellipj#1(u,m)|H=ellipj(u,m);C=ellipj#1(u,m);N=ellipj#2(u,m);P=where(eq(m,0),-0.25*(u-H*C),where(eq(m,1),-0.25*(H/C-u*C),0.5*N/(m*(1-m))*((1-m)*u-ellipeinc(ellipj#3(u,m),m)+m*H*C/N)));-0.5*(H*H+2*m*H*C*P)/N
ellipj#3|u,m|ellipj#2(u,m)|H=ellipj(u,m);C=ellipj#1(u,m);N=ellipj#2(u,m);where(eq(m,0),-0.25*(u-H*C),where(eq(m,1),-0.25*(H/C-u*C),0.5*N/(m*(1-m))*((1-m)*u-ellipeinc(R,m)+m*H*C/N)))
elliprc|x,y|where(lt(y,0),0.5*(R-1/sqrt(x))/(y-x),-0.16666666666666666*elliprd(y,y,x))|where(lt(y,0),-(0.5*R+x*0.5*(R-1/sqrt(x))/(y-x))/y,-0.3333333333333333*elliprd(x,y,y))
elliprf|x,y,z|-0.16666666666666666*elliprd(y,z,x)|-0.16666666666666666*elliprd(x,z,y)|-0.16666666666666666*elliprd(x,y,z)
elliprg|x,y,z|0.25*(elliprf(x,y,z)-where(eq(x,0),0,0.3333333333333333*x*elliprd(y,z,x)))|0.25*(elliprf(x,y,z)-where(eq(y,0),0,0.3333333333333333*y*elliprd(x,z,y)))|0.25*(elliprf(x,y,z)-where(eq(z,0),0,0.3333333333333333*z*elliprd(x,y,z)))
elliprd|x,y,z|-|-|-
hyp0f1|v,z|-|hyp0f1(v+1,z)/v
hyp1f1|a,b,x|-|-|a/b*hyp1f1(a+1,b+1,x)
hyp2f1|a,b,c,z|-|-|-|a*b/c*hyp2f1(a+1,b+1,c+1,z)
hyperu|a,b,x|-|-|-a*hyperu(a+1,b+1,x)
wright_bessel|a,b,x|-|-|wright_bessel(a,a+b,x)
log_wright_bessel|a,b,x|-|-|exp(log_wright_bessel(a,a+b,x)-R)
eval_legendre|n,x|-|where(eq(n,0),0,0.5*(n+1)*eval_jacobi(n-1,1,1,x))
eval_sh_legendre|n,x|-|where(eq(n,0),0,(n+1)*eval_jacobi(n-1,1,1,2*x-1))
eval_chebyt|n,x|-|where(eq(n,0),0,n*eval_chebyu(n-1,x))
eval_chebyc|n,x|-|where(eq(n,0),0,n*eval_chebyu(n-1,0.5*x))
eval_sh_chebyt|n,x|-|where(eq(n,0),0,2*n*eval_chebyu(n-1,2*x-1))
eval_chebyu|n,x|-|where(eq(n,0),0,2*eval_gegenbauer(n-1,2,x))
eval_chebys|n,x|-|where(eq(n,0),0,eval_gegenbauer(n-1,2,0.5*x))
eval_sh_chebyu|n,x|-|where(eq(n,0),0,4*eval_gegenbauer(n-1,2,2*x-1))
eval_jacobi|n,alpha,beta,x|-|-|-|where(eq(n,0),0,0.5*(n+alpha+beta+1)*eval_jacobi(n-1,alpha+1,beta+1,x))
eval_sh_jacobi|n,p,q,x|-|-|-|where(eq(n,0),0,(n+p)*eval_jacobi(n-1,p-q+1,q,2*x-1)/binom(2*n+p-1,n))
eval_gegenbauer|n,alpha,x|-|-|where(eq(n,0),0,2*alpha*eval_gegenbauer(n-1,alpha+1,x))
eval_laguerre|n,x|-|where(eq(n,0),0,-eval_genlaguerre(n-1,1,x))
eval_genlaguerre|n,alpha,x|-|-|where(eq(n,0),0,-eval_genlaguerre(n-1,alpha+1,x))
assoc_laguerre|x,n,k:0|where(eq(n,0),0,-eval_genlaguerre(n-1,k+1,x))|-|-
eval_hermite|n,x|-|where(eq(n,0),0,2*n*eval_hermite(n-1,x))
eval_hermitenorm|n,x|-|where(eq(n,0),0,n*eval_hermitenorm(n-1,x))
lpmv|m,v,x|-|-|where(eq(m,0)*eq(abs(x),1),0.5*v*(v+1)*x*R,((v+m)*lpmv(m,v-1,x)-v*x*R)/(1-x*x))
betainc|a,b,x|-|-|beta.pdf(x,a,b)
betaincc|a,b,x|-|-|-beta.pdf(x,a,b)
betaincinv|a,b,y|-|-|1/beta.pdf(R,a,b)
betainccinv|a,b,y|-|-|-1/beta.pdf(R,a,b)
gammainc|a,x|-|gamma.pdf(x,a)
gammaincc|a,x|-|-gamma.pdf(x,a)
gammaincinv|a,y|-|1/gamma.pdf(R,a)
gammainccinv|a,y|-|-1/gamma.pdf(R,a)
stdtr|df,t|-|t.pdf(t,df)
stdtrit|df,p|-|1/t.pdf(R,df)
chdtr|v,x|-|chi2.pdf(x,v)
chdtrc|v,x|-|-chi2.pdf(x,v)
chdtri|v,p|-|-1/chi2.pdf(R,v)
fdtr|dfn,dfd,x|-|-|f.pdf(x,dfn,dfd)
fdtrc|dfn,dfd,x|-|-|-f.pdf(x,dfn,dfd)
fdtri|dfn,dfd,p|-|-|1/f.pdf(R,dfn,dfd)
gdtr|a,b,x|x*gamma.pdf(a*x,b)|-|a*gamma.pdf(a*x,b)
gdtrc|a,b,x|-x*gamma.pdf(a*x,b)|-|-a*gamma.pdf(a*x,b)
gdtria|p,b,x|1/(x*gamma.pdf(R*x,b))|-|-R/x
gdtrix|a,b,p|-R/a|-|1/(a*gamma.pdf(a*R,b))
bdtr|k,n,p|-|-|where(ge(floor(k),n),0,-beta.pdf(p,floor(k)+1,n-floor(k)))
bdtrc|k,n,p|-|-|where(ge(floor(k),n),0,beta.pdf(p,floor(k)+1,n-floor(k)))
bdtri|k,n,y|-|-|-1/beta.pdf(R,floor(k)+1,n-floor(k))
nbdtr|k,n,p|-|-|beta.pdf(p,n,floor(k)+1)
nbdtrc|k,n,p|-|-|-beta.pdf(p,n,floor(k)+1)
nbdtri|k,n,y|-|-|1/beta.pdf(R,n,floor(k)+1)
pdtr|k,m|-|-gamma.pdf(m,floor(k)+1)
pdtrc|k,m|-|gamma.pdf(m,floor(k)+1)
pdtri|k,y|-|-1/gamma.pdf(R,floor(k)+1)
kolmogorov|y|-kstwobign.pdf(y)
kolmogi|p|-1/kstwobign.pdf(R)
smirnov|n,d|-|-ksone.pdf(d,n)
smirnovi|n,p|-|-1/ksone.pdf(R,n)
nrdtrimn|p,std,x|Q=(x-R)/std;-2.5066282746310002*std*exp(0.5*Q*Q)|-(x-R)/std|1
nrdtrisd|mn,p,x|-R/(x-mn)|Q=(x-mn)/R;-2.5066282746310002*R/Q*exp(0.5*Q*Q)|R/(x-mn)
chndtr|x,df,nc|ncx2.pdf(x,df,nc)|-|-ncx2.pdf(x,df+2,nc)
chndtrix|p,df,nc|1/ncx2.pdf(R,df,nc)|-|ncx2.pdf(R,df+2,nc)/ncx2.pdf(R,df,nc)
chndtrinc|x,df,p|ncx2.pdf(x,df,R)/ncx2.pdf(x,df+2,R)|-|-1/ncx2.pdf(x,df+2,R)
nctdtr|df,nc,t|-|-|nct.pdf(t,df,nc)
nctdtrit|df,nc,p|-|-|1/nct.pdf(R,df,nc)
ncfdtr|dfn,dfd,nc,f|-|-|-|ncf.pdf(f,dfn,dfd,nc)
ncfdtri|dfn,dfd,nc,p|-|-|-|1/ncf.pdf(R,dfn,dfd,nc)
tklmbda|x,lmbda|tukeylambda.pdf(x,lmbda)|F=tukeylambda.pdf(x,lmbda);Q=tukeylambda.sf(x,lmbda);P=log(R);L=log(Q);where(eq(F,0),0,-F*where(lt(abs(lmbda),0.001),0.5*(P*P-L*L),(pow(R,lmbda)*P-pow(Q,lmbda)*L-x)/lmbda))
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
