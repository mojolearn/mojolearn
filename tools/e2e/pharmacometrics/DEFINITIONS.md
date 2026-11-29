# Definitions, quoted from the sources (2026-11-29)

Quotes are copied verbatim from the fetched pages and files. Where a page could only be read through a text
extraction tool, the entry says so. "NOT FOUND" means not found in a public source.

## 1. Objective function value (OFV / OBJF) and the n*log(2*pi) constant

**NONMEM.** The NONMEM 7.5.1 listing of the PHENO example prints, after the estimation step:

```
 TOTAL DATA POINTS NORMALLY DISTRIBUTED (N):          155
 N*LOG(2PI) CONSTANT TO OBJECTIVE FUNCTION:    284.87094529344853
 OBJECTIVE FUNCTION VALUE WITHOUT CONSTANT:    586.27605628520962
 OBJECTIVE FUNCTION VALUE WITH CONSTANT:       871.14700157865809
 REPORTED OBJECTIVE FUNCTION DOES NOT CONTAIN CONSTANT
```
and in its option echo: `INCLUDE CONSTANT TERM TO PRIOR (PRIORC):   NO` and
`INCLUDE CONSTANT TERM TO OMEGA (ETA) (OLNTWOPI):NO`.
Source: https://raw.githubusercontent.com/pharmpy/pharmpy/main/src/pharmpy/internals/example_models/pheno.lst
(lines 205-206 and 253-261). The defining text in the NONMEM Users Guides (nonmem.iconplc.com) is NOT FOUND: the site
returns 401 Unauthorized.

**nlmixr2: the FOCEi objective.** `foceiControl(adjLik=)` reference, https://nlmixr2.org/reference/foceiControl.html:
> "In nlmixr2, the objective function matches NONMEM's objective function, which removes a 2*pi constant from the
> likelihood calculation. If this is TRUE, the likelihood function is adjusted by this 2*pi factor. When adjusted this
> number more closely matches the likelihood approximations of nlme, and SAS approximations. Regardless of if this is
> turned on or off the objective function matches NONMEM's objective function."

nlmixr2est NEWS, https://cran.r-project.org/web/packages/nlmixr2est/news/news.html:
> "foceiControl(adjLik=TRUE) uses the NONMEM-style objective function throughout. foceiControl(adjLik=FALSE) uses the
> adjusted objective function throughout, and adjusts it back to the NONMEM objective function."

> "To calculate the total focei/foce objective function, the sum of the likelihoods still need to be adjusted by the
> omega/eta contribution, and the individual Hessians, and possibly the NONMEM objective function offset constant."

How "both" are reported: `print(fit)` shows the NONMEM-convention `OBJF` and, beside it, `Log-likelihood`, `AIC`,
`BIC` (for example `FOCEi 116.8076 373.4073 393.587 -179.7037`, https://nlmixr2.org/articles/running_nlmixr.html).
A sentence that says in so many words that `Log-likelihood`/`AIC` carry the 2*pi term while `OBJF` does not is NOT
FOUND; the adjLik text above is the closest primary statement.

Fidler et al. 2019, CPT:PSP 8:621-633, doi:10.1002/psp4.12445 (Europe PMC PMC6765694):
> "When CWRES are calculated, a NONMEM‐compatible objective function value (OBJF) proportional to minus twice the log
> likelihood of the model given the data is calculated using the FOCEi method regardless of the estimation method used."
> "The OBJF difference is approximately chi‐square distributed and can be used to compare nested models regardless of
> estimation method. It is, however, important to note that in doing so the assumption is made that FOCEi is the
> correct approximation to the likelihood across the methods."

SAEM objective in nlmixr2, https://nlmixr2.org/articles/saem.html:
> "A note on the objective: SAEM's reported -2LL is computed by a separate likelihood step (importance sampling or
> Gaussian quadrature) with its own constant convention, so it is not directly comparable to a FOCEI or IMP objective."

(SAEM fits print the header "nlmixr² SAEM OBJF by FOCEi approximation".)

IMP-family objectives, https://nlmixr2.org/articles/imp-impmap-qrpem.html:
> "fit$objf – the value printed by print(fit) and used by AIC()/BIC() – is the FOCEI (Laplace) objective evaluated at
> the converged EM estimates." ... "fit$env$impObj is the importance-sampling -2LL".

saemix: the -2LL is reported for three approximations ("Likelihood computed by linearisation", "by importance
sampling", "by Gaussian quadrature"), with "AIC = −2LL + 2p, BIC = −2LL + p ln(ntot)" (Comets et al. 2017, JSS 80(3),
eq. 11). Whether saemix's -2LL includes the 2*pi constant: NOT FOUND stated.

## 2. CWRES

Fidler et al. 2019 (above): CWRES are requested with `table=list(cwres=TRUE)`; the quoted OBJF sentence ties CWRES to
the FOCEi objective. nlmixr2est reference (https://cran.r-project.org/web/packages/nlmixr2est/refman/nlmixr2est.html):
`addCwres(fit, focei = TRUE, updateObject = TRUE, envir = parent.frame(1))`, "This returns a new fit object with CWRES
attached"; table option `cwres`: "When TRUE, request CWRES and FOCEi likelihood".

xpose4 `compute.cwres` (https://raw.githubusercontent.com/cran/xpose4/master/man/compute.cwres.Rd):
> "CWRES are an extension of the weighted residuals (WRES), but are calculated based on the first-order with
> conditional estimation (FOCE) method of linearizing a pharmacometric model (WRES are calculated based on the
> first-order (FO) method)."

Primary paper: Hooker AC, Staatz CE, Karlsson MO (2007), "Conditional weighted residuals (CWRES): a model diagnostic
for the FOCE method", Pharm Res 24(12):2187-2197, doi:10.1007/s11095-007-9361-x. Its formula text: NOT FOUND (not
open access to this search). A written-out CWRES formula from nlmixr2: NOT FOUND.

## 3. Shrinkage

Savic RM, Karlsson MO (2009), AAPS J 11(3):558-569, https://pmc.ncbi.nlm.nih.gov/articles/PMC2758126/ (read through a
web text extraction tool; Eqs. 4 and 5 are images on the page). Abstract wording:
> "(η-shrinkage, quantified as 1-SD(ηEBE)/ω)" ... "(ε-shrinkage, quantified as 1-SD(IWRES))"

Methods, section "Definition of η- and ε-Shrinkage": "η- and ε-shrinkage are calculated using Eqs. 4 and 5."

NONMEM 7.5.1 reports both an SD form and a variance form (labels only; the defining text is NOT FOUND publicly):
`ETASHRINKSD(%)`, `ETASHRINKVR(%)`, `EBVSHRINKSD(%)`, `EBVSHRINKVR(%)`, `EPSSHRINKSD(%)`, `EPSSHRINKVR(%)` (pheno.lst
lines 248-254).

nlmixr2 prints a `Shrink(SD)%` column per eta (`print(fit)`), and the refman says of `fit$shrink`: "This is a table of
shrinkages for all the individual ETAs as well as the variance shrinkage as well as summary statistics for the ETAs
and Residual Error". The exact nlmixr2 formula: NOT FOUND.

## 4. How nlmixr2 parameterises omega and the residual error

Omega (the `~` lines in `ini()` are variances/covariances of eta), https://nlmixr2.org/articles/running_nlmixr.html:
> "the variance/covariance matrix of these deviations are is also estimated (in NONMEM this is the "OMEGA" matrix).
> These also take initial estimates. In nlmixr, these are specified by the ~ operator."
> "Simple variances are specified by the variable name and the estimate separated by ~"
> "Correlated parameters are specified by the sum of the variable labels and then the lower triangular matrix of the
> covariance is specified on the left handed side of the equation."

https://nlmixr2.org/articles/addingCovariances.html (comments in the model): `## var(eta.cl)` and
`eta.cl + eta.v ~ c(1, 0.01, 1) ## cov(eta.cl, eta.v), var(eta.v)`. The SAEM article plots the history columns
`"V(eta.ka)", "V(eta.cl)", "V(eta.v)"` and prints `diag(fit$omega)`. `print(fit)` notes "Full BSV covariance ($omega)
or correlation ($omegaR; diagonals=SDs)"; the printed `BSV(CV%)` column is a CV, not the omega.

Residual error parameters are standard deviations. nlmixr2est refman, `addProp` option:
> "Type of additive-plus-proportional error: "combined1", where standard deviations add: y = f + (a + b×f^c) × ε; or
> "combined2", where variances add: y = f + sqrt(a^2 + b^2×f^(2×c)) × ε. Here y = observed, f = predicted, a = additive
> sd, b = proportional/power sd, c = power exponent (1 in the proportional case)."

running_nlmixr: "Residual error estimates should be coded as population estimates (i.e. using = or <-, not ~)."
The models name them `add.sd`, `prop.err`, `pkadd.err`, `pdadd.err`. NONMEM, by contrast, estimates SIGMA as a
variance (for example `SIGMA(1,1)` in the .ext files) unless `$SIGMA ... SD`/`STANDARD` is coded, and `$OMEGA` values
are variances unless `STANDARD`/`SD`/`CORRELATION` is coded (the DDMoRe warfarin stream uses
`$OMEGA BLOCK(2) STANDARD CORRELATION` for its initials; the listing still prints "OMEGA - COV MATRIX FOR RANDOM EFFECTS"). This NONMEM convention is stated from general knowledge; a quoted
NONMEM Users Guide sentence for this: NOT FOUND (guides behind 401).

Monolix (for comparison), Rsmlx demo project: `ka = {distribution=logNormal, typical=ka_pop, sd=omega_ka}` and
`errorModel=constant(a1)`, i.e. Monolix `omega_*` are SDs of the random effect
(https://raw.githubusercontent.com/cran/Rsmlx/master/inst/extdata/RsmlxDemo1.mlxtran).
