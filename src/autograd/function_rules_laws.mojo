# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE LOCATION-SCALE DISTRIBUTIONS' DERIVATIVES (lane w881, 2026-12-25; docs/plans/SCIENTIFIC_COMPOSITION.md part (d)
T4, group r2). ONE RULE for logpdf, pdf, cdf, logcdf, sf and logsf of every continuous distribution of stats
(autograd/function_rules_expr.mojo `fn_law_programs`), and one row a law here. With X = (x - loc) / scale, f the
standard density and F the standard distribution function, every one of the six is, in x, loc and scale:

  logpdf   d/dx = s / scale     d/dloc = -s / scale     d/dscale = -(1 + X s) / scale          s = d log f / dX
  pdf      pdf times the derivatives of logpdf
  cdf      d/dx = p             d/dloc = -p             d/dscale = -X p                        p = the law's own pdf
  sf       the derivatives of cdf with the other sign
  logcdf, logsf   the same with p = exp(logpdf - logcdf) (or logsf), so that a far tail does not divide 0 by 0

so a row holds what differs between the laws only (core/schema/function_templates/stats_continuous.json's "density"
and "law", from which each was written):

  law | shapes | log density | distribution function

  shapes           `a` a derivative in all six functions; `a-` in logpdf and pdf only; `a--` in none
  log density      log f(X) up to a constant: differentiated by autograd/function_rules_expr.mojo `rule_diff` in X and
                   in each shape. A leading ":" gives the derivatives themselves (X's, then each served shape's, parted by &)
                   where the differentiated form would lose digits. "none": the derivative of the density has no closed
                   form in the library's functions, and logpdf and pdf have no rule
  distribution     a function t(X, shapes) through which alone F depends on them (F = H(t), H free of the shapes; it may
                   be another H on each side of a point): dF/dshape = f (dt/dshape) / (dt/dX), which neither overflows
                   nor cancels in a tail. "F:" gives F itself, a leading ":" the derivatives of F in each served shape (parted
                   by &). Empty: no shape is served there

WHICH SHAPES ARE REFUSED, AND WHY. In cdf, logcdf, sf and logsf: every shape that enters as the first arguments of an
incomplete gamma or beta function (beta, betaprime, chi, chi2, dgamma, erlang, f, gamma, gengamma a, gennorm, halfgennorm, invgamma,
jf_skew_t, loggamma, nakagami, pearson3, rdist, t) and those of laws whose distribution function is an integral
(gausshyper, genhyperbolic, geninvgauss, norminvgauss, rel_breitwigner, vonmises, vonmises_line): the derivative is no
finite expression of the library's functions. In all six: the order of a Bessel function (genhyperbolic p, geninvgauss
p, ncx2 df), the first three parameters of a hypergeometric function (gausshyper a, b, c), a whole number (irwinhall,
ksone, kstwo n). ksone, kstwo, kstwobign, landau, levy_stable, ncf, nct and studentized_range have x, loc and scale in
cdf, logcdf, sf and logsf (their density is the library's) and no rule in pdf and logpdf. A refused shape given as data
(a tensor that requires no gradient) is served.

OUTSIDE THE SUPPORT the function is constant (pdf 0, logpdf -inf) and every derivative is 0; a parameter outside its
domain gives NaN, as the function does. The constants: ~/mojolearn-evidence/w881/constants.tsv.
State: none; no code but the table."""

comptime LAW_RULES: StaticString = """
alpha|a|-0.5*(a-1/X)*(a-1/X)-2*log(X)-log_ndtr(a)|log_ndtr(a-1/X)-log_ndtr(a)
anglit||log(cos(2*X))|
arcsine||-0.5*log(X)-0.5*log(1-X)|
argus|chi|log(X)+0.5*log(1-X*X)-0.5*chi*chi*(1-X*X)+3*log(chi)-log(gammainc(1.5,0.5*chi*chi))|gammainc(1.5,0.5*chi*chi*(1-X*X))/gammainc(1.5,0.5*chi*chi)
beta|a-,b-|xlogy(a-1,X)+xlogy(b-1,1-X)-lgamma(a)-lgamma(b)+lgamma(a+b)|
betaprime|a-,b-|xlogy(a-1,X)-(a+b)*log1p(X)-lgamma(a)-lgamma(b)+lgamma(a+b)|
bradford|c|log(c)-log1p(c*X)-log(log1p(c))|log1p(c*X)/log1p(c)
burr|c,d|log(c)+log(d)-(c+1)*log(X)-(d+1)*softplus(-c*log(X))|d*softplus(-c*log(X))
burr12|c,d|log(c)+log(d)+xlogy(c-1,X)-(d+1)*softplus(c*log(X))|d*softplus(c*log(X))
cauchy||-log1p(X*X)|
chi|df-|xlogy(df-1,X)-0.5*X*X-0.34657359027997264*df-lgamma(0.5*df)|
chi2|df-|xlogy(0.5*df-1,X)-0.5*X-0.34657359027997264*df-lgamma(0.5*df)|
cosine||log(1+cos(X))|
crystalball|beta,m|L=log(m/beta-beta-X)-log(m/beta);where(gt(X,-beta),-0.5*X*X,-0.5*beta*beta-m*L)-log(m/(beta*(m-1))*exp(-0.5*beta*beta)+1.2533141373155003*(1+erf(0.7071067811865476*beta)))|F:C=m/(beta*(m-1))*exp(-0.5*beta*beta);E=1.2533141373155003*erf(0.7071067811865476*beta);L=log(m/beta-beta-X)-log(m/beta);where(gt(X,-beta),C+E+1.2533141373155003*erf(0.7071067811865476*X),C*exp((1-m)*L))/(C+E+1.2533141373155003)
dgamma|a-|xlogy(a-1,abs(X))-abs(X)-lgamma(a)|
dpareto_lognorm|u,s,a,b|Y=(log(X)-u)/s;P=log_ndtr(Y-a*s)+0.5*(a*s-Y)*(a*s-Y);Q=log_ndtr(-b*s-Y)+0.5*(b*s+Y)*(b*s+Y);log(a)+log(b)-log(a+b)-log(X)-0.5*Y*Y+P+softplus(Q-P)|F:Y=(log(X)-u)/s;P=log_ndtr(Y-a*s)+0.5*a*s*(a*s-2*Y);Q=log_ndtr(-b*s-Y)+0.5*b*s*(b*s+2*Y);ndtr(Y)-(b*exp(P)-a*exp(Q))/(a+b)
dweibull|c|log(c)+xlogy(c-1,abs(X))-pow(abs(X),c)|c*log(abs(X))
erlang|a-|xlogy(a-1,X)-X-lgamma(a)|
expon||-X|
exponnorm|K|0.5/(K*K)-X/K+log_ndtr(X-1/K)-log(K)|:-(0.3989422804014327*exp(-0.5*X*X)+(X-1/K)*exp(0.5/(K*K)-X/K+log_ndtr(X-1/K)))/(K*K)
exponpow|b|U=pow(X,b);log(b)+xlogy(b-1,X)+U-exp(U)|b*log(X)
exponweib|a,c|U=pow(X,c);log(a)+log(c)+(a-1)*log(-expm1(-U))-U+xlogy(c-1,X)|a*log(-expm1(-pow(X,c)))
f|dfn-,dfd-|0.5*dfn*log(dfn)+0.5*dfd*log(dfd)+xlogy(0.5*dfn-1,X)-0.5*(dfn+dfd)*log(dfd+dfn*X)-lgamma(0.5*dfn)-lgamma(0.5*dfd)+lgamma(0.5*(dfn+dfd))|
fatiguelife|c|log(X+1)-0.5*(X-1)*(X-1)/(X*c*c)-log(c)-1.5*log(X)|(sqrt(X)-1/sqrt(X))/c
fisk|c|log(c)-(c+1)*log(X)-2*softplus(-c*log(X))|c*log(X)
foldcauchy|c|log(1/(1+(X-c)*(X-c))+1/(1+(X+c)*(X+c)))|atan(X-c)+atan(X+c)
foldnorm|c|-0.5*(X-c)*(X-c)+softplus(-2*c*X)|:0.3989422804014327*(exp(-0.5*(X+c)*(X+c))-exp(-0.5*(X-c)*(X-c)))
gamma|a-|xlogy(a-1,X)-X-lgamma(a)|
gausshyper|a--,b--,c--,z-|xlogy(a-1,X)+xlogy(b-1,1-X)-c*log(1+z*X)-log(hyp2f1(c,a,a+b,-z))|
genexpon|a,b,c|E=-expm1(-c*X);log(a+b*E)-(a+b)*X+b*E/c|(a+b)*X+b*expm1(-c*X)/c
genextreme|c|L=ld(-X,c);(1-c)*L-exp(L)|ld(-X,c)
gengamma|a-,c|log(abs(c))+xlogy(c*a-1,X)-exp(c*log(X))-lgamma(a)|c*log(X)
genhalflogistic|c|L=ld(-X,c);(1-c)*L-2*softplus(L)|ld(-X,c)
genhyperbolic|p--,a-,b-|S=sqrt(1+X*X);H=(a-b)*(a+b);0.5*p*log(H)-(p-0.5)*log(a)-logkv(p,sqrt(H))+logkv(p-0.5,a*S)+(p-0.5)*log(S)+b*X|
geninvgauss|p--,b-|xlogy(p-1,X)-0.5*b*(X+1/X)-logkv(p,b)|
genlogistic|c|log(c)-X-(c+1)*softplus(-X)|c*softplus(-X)
gennorm|beta-|log(beta)-pow(abs(X),beta)-lgamma(1/beta)|
genpareto|c|-(1+c)*ld(X,c)|ld(X,c)
gibrat||-0.5*log(X)*log(X)-log(X)|
gompertz|c|log(c)+X-c*expm1(X)|c*expm1(X)
gumbel_l||X-exp(X)|
gumbel_r||-X-exp(-X)|
halfcauchy||-log1p(X*X)|
halfgennorm|beta-|log(beta)-pow(X,beta)-lgamma(1/beta)|
halflogistic||-X-2*softplus(-X)|
halfnorm||-0.5*X*X|
hypsecant||-X-softplus(-2*X)|
invgamma|a-|-(a+1)*log(X)-1/X-lgamma(a)|
invgauss|mu|-0.5*(X-mu)*(X-mu)/(X*mu*mu)-1.5*log(X)|:-2/(mu*mu)*exp(2/mu+log_ndtr(-(X/mu+1)/sqrt(X)))
invweibull|c|log(c)-(c+1)*log(X)-exp(-c*log(X))|c*log(X)
irwinhall|n--|:where(eq(n,1),0,(irwinhall.pdf(X,n-1)-irwinhall.pdf(X-1,n-1))/irwinhall.pdf(X,n))|
jf_skew_t|a-,b-|S=sqrt(a+b+X*X);(a+0.5)*where(lt(X,0),log(a+b)-log(S)-log(S-X),log1p(X/S))+(b+0.5)*where(gt(X,0),log(a+b)-log(S)-log(S+X),log1p(-X/S))-lgamma(a)-lgamma(b)+lgamma(a+b)-0.5*log(a+b)-0.6931471805599453*(a+b)|
johnsonsb|a,b|W=a+b*(log(X)-log(1-X));log(b)-0.5*W*W-log(X)-log(1-X)|a+b*(log(X)-log(1-X))
johnsonsu|a,b|W=a+b*asinh(X);log(b)-0.5*W*W-0.5*log1p(X*X)|a+b*asinh(X)
kappa3|a|log(a)-(1+1/a)*log(a+pow(X,a))|log(X)-log(a+pow(X,a))/a
kappa4|h,k|L=ld(-X,k);(1-k)*L+(1-h)*ld(-exp(L),h)|ld(-exp(ld(-X,k)),h)
ksone|n--|none|
kstwo|n--|none|
kstwobign||none|
landau||none|
laplace||-abs(X)|
laplace_asymmetric|kappa|where(ge(X,0),-kappa*X,X/kappa)-log(kappa+1/kappa)|where(ge(X,0),-kappa*X-log1p(kappa*kappa),2*log(kappa)-log1p(kappa*kappa)+X/kappa)
levy||-0.5/X-1.5*log(X)|
levy_l||-0.5/abs(X)-1.5*log(abs(X))|
levy_stable|alpha--,beta--|none|
loggamma|c-|c*X-exp(X)-lgamma(c)|
logistic||-X-2*softplus(-X)|
loglaplace|c|log(c)+where(lt(X,1),c-1,-c-1)*log(X)|c*log(X)
lognorm|s|V=log(X)/s;-0.5*V*V-log(X)-log(s)|log(X)/s
loguniform|a,b|-log(X)-log(log(b)-log(a))|(log(X)-log(a))/(log(b)-log(a))
lomax|c|log(c)-(c+1)*log1p(X)|c*log1p(X)
maxwell||2*log(X)-0.5*X*X|
mielke|k,s|log(k)+xlogy(k-1,X)-(1+k/s)*softplus(s*log(X))|k/s*softplus(-s*log(X))
moyal||-0.5*(X+exp(-X))|
nakagami|nu-|nu*log(nu)+xlogy(2*nu-1,X)-nu*X*X-lgamma(nu)|
ncf|dfn--,dfd--,nc--|none|
nct|df--,nc--|none|
ncx2|df--,nc|-0.5*(X+nc)+xlogy(0.5*df-1,X)+logivs(0.5*df-1,nc*X)|:-ncx2.pdf(X,df+2,nc)
norm||-0.5*X*X|
norminvgauss|a-,b-|S=sqrt(1+X*X);log(a)+logkv(1,a*S)-log(S)+sqrt((a-b)*(a+b))+b*X|
pareto|b|log(b)-(b+1)*log(X)|b*log(X)
pearson3|skew-|:W=0.5*skew*X;Q=0.25*skew*skew;A=1/Q;H=where(lt(abs(W),0.1),0.3333333333333333-W*(0.25-W*(0.2-W*(0.16666666666666666-W*0.14285714285714285))),(log1p(W)-W+0.5*W*W)/(W*W*W));-(2*X+skew)/(2+skew*X)&where(lt(Q,0.16),-0.5*skew*(0.08333333333333333-Q*Q*(0.008333333333333333-Q*Q*0.003968253968253968)),(1-2*A*(log(A)-digamma(A)))/skew)+X*X*X*(0.5/(1+W)-H)-0.5*X/(1+W)|
powerlaw|a|log(a)+xlogy(a-1,X)|a*log(X)
powerlognorm|c,s|V=log(X)/s;log(c)-log(X)-log(s)-0.5*V*V+(c-1)*log_ndtr(-V)|c*log_ndtr(-log(X)/s)
powernorm|c|log(c)-0.5*X*X+(c-1)*log_ndtr(-X)|c*log_ndtr(-X)
rayleigh||log(X)-0.5*X*X|
rdist|c-|xlogy(0.5*c-1,1-X)+xlogy(0.5*c-1,1+X)+lgamma(0.5*c+0.5)-lgamma(0.5*c)|
recipinvgauss|mu|-0.5*(1-mu*X)*(1-mu*X)/(X*mu*mu)-0.5*log(X)|:2/(mu*mu)*exp(2/mu+log_ndtr(-(1/mu+X)/sqrt(X)))
rel_breitwigner|rho-|H=rho*rho;2*log(rho)+0.5*log(H+1)-0.5*log(H+rho*sqrt(H+1))-log((X*X-H)*(X*X-H)+H)|
rice|b|log(X)-0.5*(X*X+b*b)+logi0(b*X)|:-2*b*ncx2.pdf(X*X,4,b*b)
semicircular||0.5*log(1-X)+0.5*log(1+X)|
skewcauchy|a|V=X/(1+a*sign(X));-log1p(V*V)|:K=1+a*sign(X);V=X/K;sign(X)*((skewcauchy.cdf(X,a)-0.5*(1-a))/K-0.3183098861837907*V/(1+V*V))-0.5
skewnorm|a|-0.5*X*X+log_ndtr(a*X)|:-0.3183098861837907*exp(-0.5*X*X*(1+a*a))/(1+a*a)
studentized_range|k--,df--|none|
t|df-|:Q=X*X/df;-X*(1+1/df)/(1+Q)&0.5*(digamma(0.5*df+0.5)-digamma(0.5*df)-1/df-log1p(Q)+(1+1/df)*Q/(1+Q))|
trapezoid|c,d|where(lt(X,c),log(X)-log(c),where(gt(X,d),log(1-X)-log(1-d),0))-log(1+d-c)|where(lt(X,c),2*log(X)-log(c)-log(1+d-c),where(gt(X,d),2*log(1-X)-log(1-d)-log(1+d-c),(2*X-c)/(1+d-c)))
triang|c|where(lt(X,c),log(X)-log(c),log(1-X)-log(1-c))|where(lt(X,c),2*log(X)-log(c),2*log(1-X)-log(1-c))
truncexpon|b|-X-log(-expm1(-b))|expm1(-X)/expm1(-b)
truncnorm|a,b|:L=where(gt(a,0),log_ndtr(-a)+log(-expm1(log_ndtr(-b)-log_ndtr(-a))),log_ndtr(b)+log(-expm1(log_ndtr(a)-log_ndtr(b))));-X&exp(-0.5*a*a-0.9189385332046727-L)&-exp(-0.5*b*b-0.9189385332046727-L)|:L=where(gt(a,0),log_ndtr(-a)+log(-expm1(log_ndtr(-b)-log_ndtr(-a))),log_ndtr(b)+log(-expm1(log_ndtr(a)-log_ndtr(b))));-exp(-0.5*a*a-0.9189385332046727-L)*truncnorm.sf(X,a,b)&-exp(-0.5*b*b-0.9189385332046727-L)*truncnorm.cdf(X,a,b)
truncpareto|b,c|log(b)-(b+1)*log(X)-log(-expm1(-b*log(c)))|expm1(-b*log(X))/expm1(-b*log(c))
truncweibull_min|c,a,b|A=pow(a,c);B=pow(b,c);log(c)+xlogy(c-1,X)-pow(X,c)+A-where(lt(B,1e30),log(-expm1(A-B)),0)|A=pow(a,c);B=pow(b,c);W=expm1(A-pow(X,c));where(lt(B,1e30),W/expm1(A-B),-W)
tukeylambda|lam|:P=tukeylambda.cdf(X,lam);Q=tukeylambda.sf(X,lam);U=pow(P,lam-1)+pow(Q,lam-1);E=-(lam-1)*(pow(P,lam-2)-pow(Q,lam-2))/U;H=log(P);L=log(Q);J=where(lt(abs(lam),0.001),0.5*(H*H-L*L),(pow(P,lam)*H-pow(Q,lam)*L-X)/lam);E/U&-(pow(P,lam-1)*H+pow(Q,lam-1)*L+E*J)/U|:P=tukeylambda.cdf(X,lam);Q=tukeylambda.sf(X,lam);H=log(P);L=log(Q);-tukeylambda.pdf(X,lam)*where(lt(abs(lam),0.001),0.5*(H*H-L*L),(pow(P,lam)*H-pow(Q,lam)*L-X)/lam)
uniform||0|
vonmises|kappa-|kappa*cos(X)-logi0(kappa)|
vonmises_line|kappa-|kappa*cos(X)-logi0(kappa)|
wald||-0.5*(X-1)*(X-1)/X-1.5*log(X)|
weibull_max|c|log(c)+xlogy(c-1,-X)-pow(-X,c)|c*log(-X)
weibull_min|c|log(c)+xlogy(c-1,X)-pow(X,c)|c*log(X)
wrapcauchy|c|log(1-c)+log(1+c)-log(1+c*c-2*c*cos(X))|log(sin(0.5*X))-log(cos(0.5*X))+log(1+c)-log(1-c)
"""
