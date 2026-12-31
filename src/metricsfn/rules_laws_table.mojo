# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DISTRIBUTIONS' DERIVATIVES (lanes w881 and w894, 2026-12-25; docs/plans/SCIENTIFIC_COMPOSITION.md part (d) T4, group
r2). ONE RULE (metricsfn/rules_laws.mojo `fn_law_programs`) for logpdf, pdf, cdf, logcdf, sf and logsf of every
continuous distribution of stats and for logpmf and pmf of the discrete ones, and one row a law here.

THE CONTINUOUS LAWS (LAW_RULES). With X = (x - loc) / scale, f the standard density and F the standard distribution
function, every one of the six is, in x, loc and scale:

  logpdf   d/dx = s / scale     d/dloc = -s / scale     d/dscale = -(1 + X s) / scale          s = d log f / dX
  pdf      pdf times the derivatives of logpdf
  cdf      d/dx = p             d/dloc = -p             d/dscale = -X p                        p = the law's own pdf
  sf       the derivatives of cdf with the other sign
  logcdf, logsf   the same with p = exp(logpdf - logcdf) (or logsf), so that a far tail does not divide 0 by 0

so a row holds what differs between the laws only (core/schema/function_templates/stats_continuous.json's "density"
and "law", from which each was written):

  law | shapes | log density | distribution function | limit

  A row calls another law's function by its arguments alone, in the order of that law's row (`ncf.logpdf(X,a,b,c)`:
  metricsfn/rules_laws.mojo `law_named` writes in the names the differentiator reads).

  shapes           `a` a derivative in all six functions; `a-` in logpdf and pdf only; `a--` in none
  log density      log f(X) up to a constant: differentiated by autograd/function_rules_expr.mojo `rule_diff` in X and
                   in each shape. A leading ":" gives the derivatives themselves (X's, then each served shape's, parted by &)
                   where the differentiated form would lose digits or be 0 / 0 at an end. "none": the density is a sum or an
                   integral, whose derivative metricsfn/rules_series.mojo writes (or every argument is a whole number)
  distribution     a function t(X, shapes) through which alone F depends on them (F = H(t), H free of the shapes; it may
                   be another H on each side of a point): dF/dshape = f (dt/dshape) / (dt/dX). A leading "r:" gives
                   (dF/dshape) / f in each served shape itself (parted by &). Both are a ratio to the density, which
                   neither overflows nor cancels in a tail, and serve the logarithms too. Empty: no shape is served there
  limit            the limit of X s at X = 0, for a law whose support ends there or whose density has a pole or a corner
                   there: s may be infinite, and 0 times it is this number. With it F(0) does not depend on the scale or
                   on a shape, so in cdf, logcdf, sf and logsf their derivatives at X = 0 are 0

THE ENDS OF THE SUPPORT. Outside it the function is constant (pdf 0, logpdf -inf) and every derivative is 0. At an end
where the density is a positive number the derivative is the one from inside. Where the density is infinite (a pole)
the derivatives in x and loc are infinite, with the sign of the inside, and those in the scale their limit. Where the
function's value there is the one it has outside (a density of 0, a logarithm of -inf) the side outside is taken: 0. At a
corner inside the support (laplace at 0, a mode at |X|^c) the derivative in x is the mean of the two sides, 0, as abs has.
A parameter outside its domain gives NaN, as the function does.

WHICH SHAPES ARE REFUSED, AND WHY. In cdf, logcdf, sf and logsf: every shape that enters as the first arguments of an
incomplete gamma or beta function (beta, betaprime, chi, chi2, dgamma, erlang, f, gamma, gengamma a, gennorm, halfgennorm,
invgamma, jf_skew_t, loggamma, nakagami, pearson3, rdist, t; ncf dfn and dfd, ncx2 df and nct df) and those of laws whose
distribution function is an integral (gausshyper, genhyperbolic, geninvgauss, norminvgauss, vonmises, vonmises_line): the
derivative is a generalized hypergeometric function (2F2, 3F2) or an integral, no finite expression of the library's
functions. In all six: the order of a Bessel or parabolic cylinder function (genhyperbolic p, geninvgauss p, ncx2 df, nct
df), the first parameters of a hypergeometric function (gausshyper a, b, c; ncf dfn, dfd), a whole number (irwinhall,
ksone, kstwo n). ksone, kstwo, landau, levy_stable and studentized_range have x, loc and scale in cdf, logcdf, sf and
logsf by their rows here (their density is the library's); their pdf and logpdf, a sum of n terms or an integral, are
differentiated in metricsfn/rules_series.mojo ("none" in the row). A refused shape given as data (a tensor that requires no
gradient) is served.

THE DISCRETE LAWS (MASS_RULES), in the parameters that are not whole numbers; X = k - loc:

  law | parameters | log mass | the mass's own derivatives

  parameters       `a--` none: a whole number (nchypergeom_wallenius odds: an integral, metricsfn/rules_series.mojo). zipf's
                   and zipfian's constant is the sum 1 + 2^-a + .. by Euler's and Maclaurin's formula from the seventh term on,
                   as metricsfn/rules_discrete.mojo `_zeta` and `_harmonic` write it
  log mass         as a log density; a leading ":" gives the derivatives of each served parameter (none is X's)
  the mass's own   for pmf of a law whose parameter may lie at the end of its domain (p = 0 or 1, mu = 0), where the mass is
                   0 and its derivative is not; R is the mass. Empty: the mass times the derivative of its logarithm
logpmf where the mass is 0 has derivative 0, as every logarithm above. poisson_binom, whose p has an axis of its own, is in
metricsfn/rules_poisson_binom.mojo.

HOW THE LESS OBVIOUS ROWS ARE DERIVED.
  ncx2, ncf     mixtures of central laws by Poisson weights of nc / 2: with P the density of the mixture whose numerator has
                two degrees more, over the law's own, d log f / dnc = (P - 1) / 2, and s follows from the 0F1 and 1F1 they are
  nct           f is C (1 + X^2 / df)^(-(df + 1) / 2) e^(-nc^2 C / 2) J(z), C = 1 / (1 + X^2 / df), J the integral of
                y^df e^(-(y - z)^2 / 2); J' / J by the same law at df + 1 and the same z, which is G
  tukeylambda   X = (p^lam - q^lam) / lam, J = dX / dlam at a given p, M and N the shares of p^(lam - 1) and q^(lam - 1)
  rel_breitwigner  the integral of (x^2 - C) / D, C = rho sqrt(rho^2 + 1), is -atanh(Y) / g with g = sqrt(2 (C + rho^2)) and
                Y = g x / (x^2 + C); r is written with atanh(Y) / Y - 1, so its leading terms cancel by hand
  pearson3      log Gamma by Stirling's series where skew^2 / 4 < 0.16
The constants: ~/mojolearn-evidence/w881/constants.tsv and ~/mojolearn-evidence/w894/constants.tsv.

PRECISION. Float32 between the operations. What that costs: alpha cdf in a at a large X loses 1e-7 X; f, t, beta and gamma
in a shape of size n lose 1e-7 log n of a derivative that falls as 1 / n^2 (t takes a series from df = 10 on); crystalball's
logcdf in beta and m is out of range above beta = 13, where every term is below float32.
State: none; no code but the tables."""

comptime LAW_RULES: StaticString = """
alpha|a|-0.5*(a-1/X)*(a-1/X)-2*log(X)-log_ndtr(a)|log_ndtr(a-1/X)-log_ndtr(a)
anglit||log(cos(2*X))|
arcsine||-0.5*log(X)-0.5*log(1-X)||-0.5
argus|chi|Y=0.5*chi*chi;M=1+Y*(0.4+Y*(0.11428571428571428+Y*(0.025396825396825397+Y*(0.004617604617604618+Y*(0.0007104007104007104+Y*(0.00009472009472009472+Y*0.000011143540555305526))))));log(X)+0.5*log(1-X*X)+where(lt(chi,1),Y*X*X-log(M),-Y*(1-X*X)+3*log(chi)-log(gammainc(1.5,Y)))|Y=0.5*chi*chi;W=Y*(1-X*X);M=1+Y*(0.4+Y*(0.11428571428571428+Y*(0.025396825396825397+Y*(0.004617604617604618+Y*(0.0007104007104007104+Y*(0.00009472009472009472+Y*0.000011143540555305526))))));N=1+W*(0.4+W*(0.11428571428571428+W*(0.025396825396825397+W*(0.004617604617604618+W*(0.0007104007104007104+W*(0.00009472009472009472+W*0.000011143540555305526))))));where(lt(chi,1),1.5*log(1-X*X)+Y*X*X+log(N)-log(M),log(gammainc(1.5,W))-log(gammainc(1.5,Y)))
beta|a-,b-|xlogy(a-1,X)+xlogy(b-1,1-X)-lgamma(a)-lgamma(b)+lgamma(a+b)||a-1
betaprime|a-,b-|xlogy(a-1,X)-(a+b)*log1p(X)-lgamma(a)-lgamma(b)+lgamma(a+b)||a-1
bradford|c|-log(ld(1,c))-log1p(c*X)|ld(X,c)/ld(1,c)
burr|c,d|log(c)+log(d)+where(lt(X,1),xlogy(c*d-1,X)-(d+1)*log1p(pow(X,c)),-(c+1)*log(X)-(d+1)*softplus(-c*log(X)))|U=c*log(X);where(lt(U,20),d*softplus(-U),U-log(d))|c*d-1
burr12|c,d|log(c)+log(d)+xlogy(c-1,X)-(d+1)*where(lt(X,1),log1p(pow(X,c)),softplus(c*log(X)))|U=c*log(X);where(gt(U,-20),d*softplus(U),U+log(d))|c-1
cauchy||-log1p(X*X)|
chi|df-|xlogy(df-1,X)-0.5*X*X-0.34657359027997264*df-lgamma(0.5*df)||df-1
chi2|df-|xlogy(0.5*df-1,X)-0.5*X-0.34657359027997264*df-lgamma(0.5*df)||0.5*df-1
cosine||2*log(cos(0.5*X))|
crystalball|beta,m|N=m/(beta*(m-1))*exp(-0.5*beta*beta)+1.2533141373155003*(1+erf(0.7071067811865476*beta));where(gt(X,-beta),-0.5*X*X,-0.5*beta*beta-m*log1p(-beta*(beta+X)/m))-log(N)|N=m/(beta*(m-1))*exp(-0.5*beta*beta)+1.2533141373155003*(1+erf(0.7071067811865476*beta));where(gt(X,-beta),log_ndtr(-X),log(m)-log(beta)-log(m-1)-0.5*beta*beta+(1-m)*log1p(-beta*(beta+X)/m))-log(N)
dgamma|a-|:where(eq(X,0),0,(a-1)/X)-sign(X)&log(abs(X))-digamma(a)||a-1
dpareto_lognorm|u,s,a,b|Y=(log(X)-u)/s;P=log_ndtr(Y-a*s)+0.5*(a*s-Y)*(a*s-Y);Q=log_ndtr(-b*s-Y)+0.5*(b*s+Y)*(b*s+Y);log(a)+log(b)-log(a+b)-log(X)-0.5*Y*Y+P+softplus(Q-P)|Y=(log(X)-u)/s;P=log_ndtr(Y-a*s)+0.5*a*s*(a*s-2*Y);Q=log_ndtr(-b*s-Y)+0.5*b*s*(b*s+2*Y);where(lt(Y,0),Q+log(a/(a+b)+exp(log_ndtr(Y)-Q)-b/(a+b)*exp(P-Q)),P+log(b/(a+b)+exp(log_ndtr(-Y)-P)-a/(a+b)*exp(Q-P)))
dweibull|c|:U=pow(abs(X),c);where(eq(X,0),0,(c-1-c*U)/X)&1/c+(1-U)*log(abs(X))|c*log(abs(X))|c-1
erlang|a-|xlogy(a-1,X)-X-lgamma(a)||a-1
expon||-X|
exponnorm|K|V=K/(1-K*X);W=V*V;where(gt(1/K-X,7),-0.5*X*X-log1p(-K*X)+log(1-W*(1-W*(3-W*(15-W*(105-W*945))))),0.5/(K*K)-X/K+log_ndtr(X-1/K)-log(K))|r:A=X-1/K;V=K/(1-K*X);W=V*V;-where(gt(1/K-X,7),(1-W*(3-W*(15-W*(105-W*(945-W*10395)))))/((1-K*X)*(1-W*(1-W*(3-W*(15-W*(105-W*945)))))),(A+0.7978845608028654/erfcx(-0.7071067811865476*A))/K)
exponpow|b|:U=pow(X,b);where(eq(b,1),0,(b-1)/X)-b*where(eq(X,0),0,U*expm1(U)/X)&1/b+log(X)*(1-U*expm1(U))|b*log(X)|b-1
exponweib|a,c|:U=pow(X,c);Z=where(lt(U,0.1),-0.5+U*(0.08333333333333333-U*U*0.001388888888888889),(U/expm1(U)-1)/U);G=where(lt(U,0.1),c*log(X)-U*(0.5-U*0.041666666666666664),where(lt(U,1),log(-expm1(-U)),log1p(-exp(-U))));where(eq(a*c,1),0,(a*c-1)/X)+c*pow(X,c-1)*((a-1)*Z-1)&1/a+G&1/c+log(X)*(a+U*((a-1)*Z-1))|r:U=pow(X,c);G=where(lt(U,0.1),c*log(X)-U*(0.5-U*0.041666666666666664),where(lt(U,1),log(-expm1(-U)),log1p(-exp(-U))));V=where(lt(U,0.1),1+U*(0.5+U*(0.16666666666666666+U*0.041666666666666664)),expm1(U)/U);X/(a*c)*where(gt(U,17),-1/U,G*V)&X*log(X)/c|a*c-1
f|dfn-,dfd-|0.5*dfn*log(dfn)+0.5*dfd*log(dfd)+xlogy(0.5*dfn-1,X)-0.5*(dfn+dfd)*log(dfd+dfn*X)-lgamma(0.5*dfn)-lgamma(0.5*dfd)+lgamma(0.5*(dfn+dfd))||0.5*dfn-1
fatiguelife|c|log(X+1)-0.5*(X-1)*(X-1)/(X*c*c)-log(c)-1.5*log(X)|(sqrt(X)-1/sqrt(X))/c
fisk|c|log(c)+where(lt(X,1),xlogy(c-1,X)-2*log1p(pow(X,c)),-(c+1)*log(X)-2*softplus(-c*log(X)))|c*log(X)|c-1
foldcauchy|c|log(1/(1+(X-c)*(X-c))+1/(1+(X+c)*(X+c)))|r:-2*c*X/(1+X*X+c*c)
foldnorm|c|-0.5*(X-c)*(X-c)+softplus(-2*c*X)|r:-tanh(c*X)
gamma|a-|xlogy(a-1,X)-X-lgamma(a)||a-1
gausshyper|a--,b--,c--,z-|xlogy(a-1,X)+xlogy(b-1,1-X)-c*log(1+z*X)-log(hyp2f1(c,a,a+b,-z))||a-1
genexpon|a,b,c|V=c*X;D=where(lt(V,0.3),0.5-V*(0.16666666666666666-V*(0.041666666666666664-V*(0.008333333333333333-V*(0.001388888888888889-V*(0.0001984126984126984-V*0.0000248015873015873))))),(V+expm1(-V))/(V*V));log(a-b*expm1(-V))-a*X-b*c*X*X*D|V=c*X;D=where(lt(V,0.3),0.5-V*(0.16666666666666666-V*(0.041666666666666664-V*(0.008333333333333333-V*(0.001388888888888889-V*(0.0001984126984126984-V*0.0000248015873015873))))),(V+expm1(-V))/(V*V));a*X+b*c*X*X*D
genextreme|c|:Q=1-c*X;L=ld(-X,c);R=1-c-exp(L);where(eq(c,1),1,-R/Q)&where(eq(R,0),0,R*ldc(-X,c))-L|r:-ldp(-X,c)
gengamma|a-,c|log(abs(c))+xlogy(c*a-1,X)-pow(X,c)-lgamma(a)|c*log(X)|c*a-1
genhalflogistic|c|:Q=1-c*X;L=ld(-X,c);R=1-c-2*sigmoid(L);where(eq(c,1),2/(2-X),-R/Q)&where(eq(R,0),0,R*ldc(-X,c))-L|r:-ldp(-X,c)
genhyperbolic|p--,a-,b-|:S=sqrt(1+X*X);Z=sqrt((a-b)*(a+b));R=where(gt(Z,0),kve(p+1,Z)/(Z*kve(p,Z)),where(lt(p,-1),0.5/(-p-1),1/Z));b-a*X/S*kve(p-1.5,a*S)/kve(p-0.5,a*S)&a*R-S*kve(p+0.5,a*S)/kve(p-0.5,a*S)&X-b*R|
geninvgauss|p--,b-|xlogy(p-1,X)-0.5*b*(X+1/X)-logkv(p,b)|
genlogistic|c|log(c)-X-(c+1)*softplus(-X)|where(lt(X,20),c*softplus(-X),X-log(c))
gennorm|beta-|:U=pow(abs(X),beta);-where(eq(X,0),0,beta*U/X)&1/beta-where(eq(X,0),0,U*log(abs(X)))+digamma(1/beta)/(beta*beta)|
genpareto|c|:Q=1+c*X;-where(eq(c,-1),0,(1+c)/Q)&-ld(X,c)-where(eq(c,-1),0,(1+c)*ldc(X,c))|r:ldp(X,c)
gibrat||-0.5*log(X)*log(X)-log(X)|
gompertz|c|log(c)+X-c*expm1(X)|c*expm1(X)
gumbel_l||X-exp(X)|
gumbel_r||-X-exp(-X)|
halfcauchy||-log1p(X*X)|
halfgennorm|beta-|log(beta)-pow(X,beta)-lgamma(1/beta)||0
halflogistic||-X-2*softplus(-X)|
halfnorm||-0.5*X*X|
hypsecant||-X-softplus(-2*X)|
invgamma|a-|-(a+1)*log(X)-1/X-lgamma(a)|
invgauss|mu|-0.5*(X-mu)*(X-mu)/(X*mu*mu)-1.5*log(X)|r:-2.5066282746310002/(mu*mu)*X*sqrt(X)*erfcx(0.7071067811865476*(X/mu+1)/sqrt(X))
invweibull|c|log(c)-(c+1)*log(X)-exp(-c*log(X))|c*log(X)
irwinhall|n--|:where(eq(n,1),0,(irwinhall.pdf(X,n-1)-irwinhall.pdf(X-1,n-1))/irwinhall.pdf(X,n))|
jf_skew_t|a-,b-|S=sqrt(a+b+X*X);(a+0.5)*where(lt(X,0),log(a+b)-log(S)-log(S-X),log1p(X/S))+(b+0.5)*where(gt(X,0),log(a+b)-log(S)-log(S+X),log1p(-X/S))-lgamma(a)-lgamma(b)+lgamma(a+b)-0.5*log(a+b)-0.6931471805599453*(a+b)|
johnsonsb|a,b|W=a+b*(log(X)-log(1-X));log(b)-0.5*W*W-log(X)-log(1-X)|a+b*(log(X)-log(1-X))
johnsonsu|a,b|W=a+b*asinh(X);log(b)-0.5*W*W-0.5*log1p(X*X)|a+b*asinh(X)
kappa3|a|log(a)-(1+1/a)*where(lt(X,1),log(a+pow(X,a)),a*log(X)+log1p(a*pow(X,-a)))|where(lt(X,1),log(X)-log(a+pow(X,a))/a,where(lt(a*log(X),20),-log1p(a*pow(X,-a))/a,-a*log(X)))|0
kappa4|h,k|:Q=1-k*X;L=ld(-X,k);E=exp(-L);G=where(eq(h,1),0,(1-h)/(E-h));R=1-k-G;V=-h*exp(L);W=where(lt(h,0),sigmoid(L+log(-h)),V/(1+V));N=where(lt(h,0),softplus(L+log(-h)),log1p(V));where(eq(k,1),where(eq(h,1),0,(1-h)/(1-h*Q)),where(le(k,0)*lt(h,0)*gt(L,0),((k-1)*where(eq(k,-1),1,exp(-(1+k)*L))+where(eq(h*k,1),0,(1-h*k)/Q))/(E-h),(k-1+G)/Q))&where(lt(abs(V),0.1),(1-h)*ldc(-exp(L),h)-ld(-exp(L),h),(where(eq(h,1),0,(1-h)*W)-N)/(h*h))&where(eq(R,0),0,R*ldc(-X,k))-L|r:Q=1-k*X;L=ld(-X,k);E=exp(-L);V=-h*exp(L);where(lt(abs(V),0.1),(1+V)*Q*exp(L)*ldc(-1,h*exp(L)),-Q*(1/h+where(lt(h,0),(E-h)*softplus(L+log(-h)),-E*entr(1+V))/(h*h)))&-ldp(-X,k)
ksone|n--|none|
kstwo|n--|none|
kstwobign||:T=1.2337005501361697/(X*X);J=exp(-8*T);where(lt(X,1),(2-10*T+4*T*T+(2-90*T)*J+324*T*(T*J))/(X*(2*T-1+(18*T-1)*J)),1/X-4*X*(1-16*exp(-6*X*X)+81*exp(-16*X*X))/(1-4*exp(-6*X*X)+9*exp(-16*X*X)))|
landau||none|
laplace||-abs(X)|
laplace_asymmetric|kappa|where(ge(X,0),-kappa*X,X/kappa)-log(kappa+1/kappa)|where(ge(X,0),-kappa*X-log1p(kappa*kappa),2*log(kappa)-log1p(kappa*kappa)+X/kappa)
levy||-0.5/X-1.5*log(X)|
levy_l||-0.5/abs(X)-1.5*log(abs(X))|
levy_stable|alpha-,beta-|none|
loggamma|c-|c*X-exp(X)-lgamma(c)|
logistic||-X-2*softplus(-X)|
loglaplace|c|log(c)+xlogy(where(lt(X,1),c-1,-c-1),X)|c*log(X)|c-1
lognorm|s|V=log(X)/s;-0.5*V*V-log(X)-log(s)|log(X)/s
loguniform|a,b|-log(X)-log(log(b)-log(a))|(log(X)-log(a))/(log(b)-log(a))
lomax|c|log(c)-(c+1)*log1p(X)|c*log1p(X)
maxwell||2*log(X)-0.5*X*X|
mielke|k,s|log(k)+where(lt(X,1),xlogy(k-1,X)-(1+k/s)*log1p(pow(X,s)),-(s+1)*log(X)-(1+k/s)*softplus(-s*log(X)))|U=s*log(X);where(lt(U,20),k/s*softplus(-U),U+log(s)-log(k))|k-1
moyal||-0.5*(X+exp(-X))|
nakagami|nu-|nu*log(nu)+xlogy(2*nu-1,X)-nu*X*X-lgamma(nu)||2*nu-1
ncf|dfn--,dfd--,nc|:W=dfd+dfn*X;P=dfn/(dfn+2)*exp(ncf.logpdf(X*dfn/(dfn+2),dfn+2,dfd,nc)-ncf.logpdf(X,dfn,dfd,nc));where(eq(dfn,2),0,(0.5*dfn-1)/X)-0.5*(dfn+dfd)*dfn/W+0.5*nc*dfd*where(eq(X,0),(dfn+dfd)/dfd,P/X)/W&0.5*P-0.5|r:W=dfd+dfn*X;P=dfn/(dfn+2)*exp(ncf.logpdf(X*dfn/(dfn+2),dfn+2,dfd,nc)-ncf.logpdf(X,dfn,dfd,nc));(X-P*W/dfn)/dfd|0.5*dfn-1
nct|df--,nc|:C=1/(1+X*X/df);Y=sqrt(1+1/df);G=where(gt(df,10000000),1,sqrt(2/df)*poch(0.5*df,0.5))*Y*exp(nct.logpdf(X*Y,df+1,nc)-nct.logpdf(X,df,nc));C*(nc*G-Y*Y*X)&X*G-nc|r:Y=sqrt(1+1/df);G=where(gt(df,10000000),1,sqrt(2/df)*poch(0.5*df,0.5))*Y*exp(nct.logpdf(X*Y,df+1,nc)-nct.logpdf(X,df,nc));nc*X/df-G*(1+X*X/df)
ncx2|df--,nc|:P=exp(ncx2.logpdf(X,df+2,nc)-ncx2.logpdf(X,df,nc));-0.5+where(eq(df,2),0,(0.5*df-1)/X)+0.5*nc*where(eq(X,0),1/df,P/X)&0.5*P-0.5|r:-exp(ncx2.logpdf(X,df+2,nc)-ncx2.logpdf(X,df,nc))|0.5*df-1
norm||-0.5*X*X|
norminvgauss|a-,b-|:S=sqrt(1+X*X);H=sqrt((a-b)*(a+b));R=k0e(a*S)/k1e(a*S);b-a*X/S*R-2*X/(S*S)&a/H-S*R&X-b/H|
pareto|b|log(b)-(b+1)*log(X)|b*log(X)
pearson3|skew-|:W=0.5*skew*X;Q=0.25*skew*skew;A=1/Q;H=where(lt(abs(W),0.1),0.3333333333333333-W*(0.25-W*(0.2-W*(0.16666666666666666-W*0.14285714285714285))),(log1p(W)-W+0.5*W*W)/(W*W*W));where(eq(abs(skew),2),-sign(skew),-(2*X+skew)/(2+skew*X))&where(lt(Q,0.16),-0.5*skew*(0.08333333333333333-Q*Q*(0.008333333333333333-Q*Q*0.003968253968253968)),(1-2*A*(log(A)-digamma(A)))/skew)+where(eq(X*X,1),0,0.5*X*(X*X-1)/(1+W))-X*X*X*H|
powerlaw|a|log(a)+xlogy(a-1,X)|a*log(X)|a-1
powerlognorm|c,s|V=log(X)/s;log(c)-log(X)-log(s)-0.5*V*V+(c-1)*log_ndtr(-V)|V=log(X)/s;where(gt(V,-12),c*log_ndtr(-V),-log(c)-log_ndtr(V))
powernorm|c|log(c)-0.5*X*X+(c-1)*log_ndtr(-X)|where(gt(X,-12),c*log_ndtr(-X),-log(c)-log_ndtr(X))
rayleigh||log(X)-0.5*X*X|
rdist|c-|xlogy(0.5*c-1,1-X)+xlogy(0.5*c-1,1+X)+lgamma(0.5*c+0.5)-lgamma(0.5*c)|
recipinvgauss|mu|-0.5*(1-mu*X)*(1-mu*X)/(X*mu*mu)-0.5*log(X)|r:2.5066282746310002/(mu*mu)*sqrt(X)*erfcx(0.7071067811865476*(1/mu+X)/sqrt(X))
rel_breitwigner|rho|H=rho*rho;T=(X-rho)*(X+rho);2*log(rho)+0.5*log(H+1)-0.5*log(H+rho*sqrt(H+1))-log(T*T+H)|r:P=rho*rho;C=rho*sqrt(P+1);O=X*X+C;I=sqrt(2*(C+P));Y=I*X/O;U=Y*Y;B=X-0.5*I;T=(X-rho)*(X+rho);A=where(lt(Y,0.3),U*(0.3333333333333333+U*(0.2+U*(0.14285714285714285+U*(0.1111111111111111+U*(0.09090909090909091+U*0.07692307692307693))))),0.5*log((O+I*X)/(B*B+0.5*rho/(sqrt(P+1)+rho)))/Y-1);0.5*X/(rho*(P+1))*(((C+2*P)*X*X-C*C)/O-(3*P+1)-(T*T+P)*A/O)
rice|b|log(X)-0.5*(X*X+b*b)+logi0(b*X)|r:-i1e(b*X)/i0e(b*X)
semicircular||0.5*log(1-X)+0.5*log(1+X)|
skewcauchy|a|V=X/(1+a*sign(X));-log1p(V*V)|r:U=abs(X)/(1+a*sign(X));S=3.141592653589793*cauchy.sf(U);-S-U*(1+U*S)
skewnorm|a|-0.5*X*X+log_ndtr(a*X)|r:-0.7978845608028654/(erfcx(-0.7071067811865476*a*X)*(1+a*a))
studentized_range|k-,df-|none|
t|df-|:Q=X*X/df;N=1/(df*df);-X*(1+1/df)/(1+Q)&0.5*(where(lt(df,10),digamma(0.5*df+0.5)-digamma(0.5*df)-1/df,N*(0.5-N*(0.25-0.5*N)))+where(lt(Q,0.1),Q*Q*ldc(1,Q),1/(1+1/Q)-log1p(Q))+1/(df*(1+1/Q)))|
trapezoid|c,d|where(lt(X,c),log(X)-log(c),where(gt(X,d),log(1-X)-log(1-d),0))-log(1+d-c)|where(lt(X,c),2*log(X)-log(c)-log(1+d-c),where(gt(X,d),2*log(1-X)-log(1-d)-log(1+d-c),(2*X-c)/(1+d-c)))
triang|c|where(lt(X,c),log(X)-log(c),log(1-X)-log(1-c))|where(lt(X,c),2*log(X)-log(c),2*log(1-X)-log(1-c))
truncexpon|b|-X-log(-expm1(-b))|r:-expm1(-X)/expm1(-b)*exp(X-b)
truncnorm|a,b|:-X&truncnorm.pdf(a,a,b)&-truncnorm.pdf(b,a,b)|r:-exp(0.5*(X-a)*(X+a)+truncnorm.logsf(X,a,b))&-exp(0.5*(X-b)*(X+b)+truncnorm.logcdf(X,a,b))
truncpareto|b,c|Z=log(c);-(b+1)*log(X)-log(Z)-log(exprel(-abs(b)*Z))+where(lt(b,0),b*Z,0)|r:Y=log(X);Z=log(c);W=where(gt(b,0),exp(b*(Y-Z))*expm1(-b*Y)/expm1(-b*Z),expm1(b*Y)/expm1(b*Z));X/b*(Y-Z*W)&-X/c*W
truncweibull_min|c,a,b|A=pow(a,c);B=pow(b,c);log(c)+xlogy(c-1,X)-pow(X,c)+A-where(lt(B,1e30),log(-expm1(A-B)),0)|r:A=pow(a,c);B=pow(b,c);U=pow(X,c);Y=exp(U-B)*expm1(A-U)/expm1(A-B);X/c*(log(X)+where(eq(U,0),0,((Y-1)*where(eq(a,0),0,A*log(a))-where(eq(Y,0),0,Y*B*log(b)))/U))&(Y-1)*where(eq(a,X),1,pow(a/X,c-1))&-where(eq(Y,0),0,Y*pow(b/X,c-1))|c-1
tukeylambda|lam|:H=tukeylambda.logcdf(X,lam);L=tukeylambda.logsf(X,lam);D=where(eq(lam,1),0,(lam-1)*(H-L));M=sigmoid(D);N=sigmoid(-D);P=exp(H);Q=exp(L);U=pow(P,lam-1)+pow(Q,lam-1);S=where(eq(lam,1),0,(1-lam)*where(gt(lam,1),(pow(P,lam-2)-pow(Q,lam-2))/(U*U),M*M*exp(-lam*H)-N*N*exp(-lam*L)));A=lam*H;B=lam*L;J=where(lt(abs(A),0.3),H*H*(0.5+A*(0.3333333333333333+A*(0.125+A*(0.03333333333333333+A*(0.006944444444444444+A*0.0011904761904761906))))),where(lt(A,-80),1,A*exp(A)-expm1(A))/(lam*lam))-where(lt(abs(B),0.3),L*L*(0.5+B*(0.3333333333333333+B*(0.125+B*(0.03333333333333333+B*(0.006944444444444444+B*0.0011904761904761906))))),where(lt(B,-80),1,B*exp(B)-expm1(B))/(lam*lam));S&-where(le(H,-3.4028234e38),where(gt(lam,1),0,H),M*H)-where(le(L,-3.4028234e38),where(gt(lam,1),0,L),N*L)-S*J|r:H=tukeylambda.logcdf(X,lam);L=tukeylambda.logsf(X,lam);A=lam*H;B=lam*L;where(lt(abs(B),0.3),L*L*(0.5+B*(0.3333333333333333+B*(0.125+B*(0.03333333333333333+B*(0.006944444444444444+B*0.0011904761904761906))))),where(lt(B,-80),1,B*exp(B)-expm1(B))/(lam*lam))-where(lt(abs(A),0.3),H*H*(0.5+A*(0.3333333333333333+A*(0.125+A*(0.03333333333333333+A*(0.006944444444444444+A*0.0011904761904761906))))),where(lt(A,-80),1,A*exp(A)-expm1(A))/(lam*lam))
uniform||0|
vonmises|kappa-|kappa*cos(X)-logi0(kappa)|
vonmises_line|kappa-|kappa*cos(X)-logi0(kappa)|
wald||-0.5*(X-1)*(X-1)/X-1.5*log(X)|
weibull_max|c|:R=abs(X);where(eq(c,1),0,(1-c)/R)+c*pow(R,c-1)&1/c+(1-pow(R,c))*log(R)|c*log(-X)|c-1
weibull_min|c|log(c)+xlogy(c-1,X)-pow(X,c)|c*log(X)|c-1
wrapcauchy|c|S=sin(0.5*X);log(1-c)+log(1+c)-log((1-c)*(1-c)+4*c*S*S)|r:2*sin(X)/((1-c)*(1+c))
"""

comptime MASS_RULES: StaticString = """
bernoulli|p|xlogy(X,p)+xlogy(1-X,1-p)|where(eq(X*(1-X),0),2*X-1,0)
betabinom|n--,a,b|lgamma(X+a)+lgamma(n-X+b)-lgamma(n+a+b)-lgamma(a)-lgamma(b)+lgamma(a+b)|
betanbinom|n--,a,b|lgamma(a+n)+lgamma(b+X)-lgamma(a+b+n+X)-lgamma(a)-lgamma(b)+lgamma(a+b)|
binom|n--,p|xlogy(X,p)+xlogy(n-X,1-p)|where(eq(n,0),0,n*(binom.pmf(X-1,n-1,p)-binom.pmf(X,n-1,p)))
boltzmann|lambda_,N--|log(-expm1(-lambda_))-lambda_*X-log(-expm1(-lambda_*N))|
dlaplace|a|log(-expm1(-a))-log1p(exp(-a))-a*abs(X)|
geom|p|log(p)+xlogy(X-1,1-p)|R/p-(X-1)*geom.pmf(X-1,p)
hypergeom|M--,n--,N--|none|
logser|p|xlogy(X,p)-log(-log1p(-p))|
nbinom|n,p|lgamma(X+n)-lgamma(n)+n*log(p)+xlogy(X,1-p)|where(eq(R,0),0,R*(digamma(X+n)-digamma(n)+log(p)))&n/p*(R-nbinom.pmf(X-1,n+1,p))
nchypergeom_fisher|M--,n--,N--,odds|:(X-nchypergeom_fisher.mean(M,n,N,odds))/odds|
nchypergeom_wallenius|M--,n--,N--,odds--|none|
nhypergeom|M--,n--,r--|none|
planck|lambda_|log(-expm1(-lambda_))-lambda_*X|
poisson|mu|xlogy(X,mu)-mu|poisson.pmf(X-1,mu)-R
randint|low--,high--|none|
skellam|mu1,mu2|:exp(skellam.logpmf(X-1,mu1,mu2)-skellam.logpmf(X,mu1,mu2))-1&exp(skellam.logpmf(X+1,mu1,mu2)-skellam.logpmf(X,mu1,mu2))-1|
yulesimon|alpha|log(alpha)+lgamma(alpha+1)-lgamma(X+alpha+1)|
zipf|a|P=a*(a+1)*(a+2);S=1+pow(2,-a)+pow(3,-a)+pow(4,-a)+pow(5,-a)+pow(6,-a)+pow(7,-a)*(7/(a-1)+0.5+a/84-P/246960+P*(a+3)*(a+4)/508243680);-a*log(X)-log(S)|
zipfian|a,n--|N=n+7;L=log(0.14285714285714285*N);P=a*(a+1)*(a+2);Q=P*(a+3)*(a+4);S=1+pow(2,-a)+pow(3,-a)+pow(4,-a)+pow(5,-a)+pow(6,-a)-pow(n+1,-a)-pow(n+2,-a)-pow(n+3,-a)-pow(n+4,-a)-pow(n+5,-a)-pow(n+6,-a)+pow(7,-a)*(7*L*exprel((1-a)*L)+0.5+a/84-P/246960+Q/508243680)-pow(N,-a)*(0.5+a/(12*N)-P/(720*N*N*N)+Q/(30240*N*N*N*N*N));-a*log(X)-log(S)|
"""
