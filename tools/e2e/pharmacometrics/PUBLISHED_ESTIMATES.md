# Published estimates: theophylline, warfarin, phenobarbital (and one IV two-compartment example)

Collected 2026-11-29 from public pages and files only. Every number is copied as printed in the source (same digits,
same scale); nothing here was computed, rounded or re-run. Raw copies of every page and file used are under `raw/`
(`raw/web/*.txt` are tag-stripped page texts, `raw/pdf/` the saemix JSS paper). "NOT FOUND" means searched and not found.

Scale key: `log` = parameter is the log of the typical value (nlmixr2 `tka` = log(ka)); `natural` = on the original
scale; `var` = variance of eta (or of eps); `SD` = standard deviation; `CV%` = nlmixr2 "BSV(CV%)" column (nlmixr2
prints only CV%, not the omega, in `print(fit)`); `-2LL` as labelled by the source.

Note on the nlmixr2.org site: every nlmixr2.org article used here shows the build date 2026-11-17 and the site navbar
shows version label `7.0.1`. The site is a development build (it documents methods such as `agq`, `imp`, `qrpem`); CRAN
`nlmixr2est` index page showed `Version: 7.2.1` on the fetch day. Use the article build date as the provenance key.

---

## 1. Theophylline (single oral dose, 12 subjects)

### 1a. nlmixr2 model (the reference model for the comparison)

Source text (nlmixr2.org articles `running_nlmixr`, `saem`, `linearized-quadrature-ladder`, `imp-impmap-qrpem`,
`babelmixr2-external-engines`, home page):

```
ini({
  tka <- 0.45      # Log Ka           (home page: tka <- log(1.57); tcl <- log(2.72); tv <- log(31.5))
  tcl <- 1         # Log Cl           (running_nlmixr linCmt version: tcl <- log(c(0, 2.7, 100)); tv <- 3.45)
  tv <- 3.45       # Log V
  eta.ka ~ 0.6
  eta.cl ~ 0.3
  eta.v ~ 0.1
  add.sd <- 0.7
})
model({
  ka <- exp(tka + eta.ka); cl <- exp(tcl + eta.cl); v <- exp(tv + eta.v)
  d/dt(depot)  <- -ka * depot
  d/dt(center) <-  ka * depot - cl / v * center
  cp <- center / v
  cp ~ add(add.sd)
})
```

- Structural: one compartment, first-order absorption, linear elimination; ODE form (running_nlmixr also fits the
  same model as `linCmt()`, closed form).
- Parameterisation: log-normal; tka, tcl, tv are logs of ka (1/h), CL (L/h), V (L). Exponential etas on all three,
  diagonal omega (`eta ~` initial value is a variance, see DEFINITIONS.md).
- Residual: additive, `add.sd` is an SD (mg/L).
- Data: `nlmixr2data::theo_sd` (132 observations + 12 dose rows; dose in mg).

| software | version | method | parameter | value | scale | source URL |
|---|---|---|---|---|---|---|
| nlmixr2 | site 7.0.1, article built 2026-11-17 | focei (linCmt(), outer: bobyqa) | OBJF | 116.8076 | -2LL, NONMEM convention (no 2pi constant) | https://nlmixr2.org/articles/running_nlmixr.html |
| " | " | " | AIC / BIC / Log-likelihood | 373.4073 / 393.587 / -179.7037 | as printed | " |
| " | " | " | tka | 0.472 (SE 0.200) | log | " |
| " | " | " | tcl | 1.01 (SE 0.0736) | log | " |
| " | " | " | tv | 3.46 (SE 0.0429) | log | " |
| " | " | " | add.sd | 0.695 (SE 0.0947) | SD, mg/L | " |
| " | " | " | BSV ka / cl / v | 69.9 / 27.0 / 13.9 | CV% | " |
| " | " | " | Shrink(SD)% ka / cl / v | 1.34 / 4.41 / 10.4 | % | " |
| " | " | " | back-transformed ka / CL / V | 1.60 / 2.75 / 31.8 | natural | " |
| nlmixr2 | " | saem (ODE) | tka / tcl / tv | 0.457 / 1.01 / 3.45 | log | " |
| " | " | " | add.sd | 0.697 | SD | " |
| " | " | " | BSV ka / cl / v | 71.0 / 26.9 / 13.8 | CV% | " |
| " | " | " | Shrink(SD)% ka / cl / v | 2.31 / 4.01 / 10.5 | % | " |
| " | " | " | OBJF | NOT PRINTED on this page (header reads "SAEM OBJF by FOCEi approximation" but no value shown) | | " |
| nlmixr2 | " | nlme (via nlmixr, pnlsTol=0.5) | OBJF / AIC / BIC / Log-likelihood | 129.4941 / 386.0938 / 406.2734 / -186.0469 | as printed | " |
| " | " | " | tka / tcl / tv | 0.454 / 1.03 / 3.45 | log | " |
| " | " | " | add.sd | 0.698 | SD | " |
| " | " | " | BSV ka / cl / v | 66.8 / 27.0 / 13.5 | CV% | " |
| nlmixr2 | home page build | saem (saemControl(print=0)) | tka / tcl / tv | 0.456 / 1.01 / 3.45 | log | https://nlmixr2.org/ |
| " | " | " | add.sd | 0.697 | SD | " |
| " | " | " | BSV ka / cl / v | 70.4 / 27.2 / 13.3 | CV% | " |
| " | " | " | Shrink(SD)% ka / cl / v | -0.398 / 3.79 / 9.73 | % | " |
| nlmixr2 | article built 2026-11-17 | focei (ODE, foceiControl(print=0L)) | tka / tcl / tv / add.sd | 0.463 / 1.012 / 3.460 / 0.694 | log, log, log, SD (round(...,3) in source) | https://nlmixr2.org/articles/saem.html |
| " | " | " | diag(omega) eta.ka / eta.cl / eta.v | 0.400 / 0.069 / 0.019 | var | " |
| " | " | saem (nBurn=250, nEm=350) | tka / tcl / tv / add.sd | 0.464 / 1.009 / 3.456 / 0.697 | as above | " |
| " | " | " | diag(omega) eta.ka / eta.cl / eta.v | 0.403 / 0.071 / 0.019 | var | " |
| nlmixr2 | article built 2026-11-17 | fo | objf / ka / bsv.ka | 128.011 / 2.901 / 0.841 | -2LL / natural / var | https://nlmixr2.org/articles/linearized-quadrature-ladder.html |
| " | " | foi | objf / ka / bsv.ka | 128.011 / 2.901 / 0.841 | " | " |
| " | " | foce | objf / ka / bsv.ka | 116.804 / 1.589 / 0.402 | " | " |
| " | " | focei | objf / ka / bsv.ka | 116.804 / 1.589 / 0.400 | " | " |
| " | " | focep | objf / ka / bsv.ka | 116.804 / 1.589 / 0.402 | " | " |
| " | " | laplace | objf / ka / bsv.ka | 116.804 / 1.592 / 0.402 | " | " |
| " | " | agq (nAGQ=3) | objf / ka / bsv.ka | 118.135 / 1.582 / 0.403 | " | " |
| nlmixr2 | article built 2026-11-17 | focei | tka / tcl / tv / add.sd | 0.465 / 1.012 / 3.460 / 0.695 | log/log/log/SD | https://nlmixr2.org/articles/imp-impmap-qrpem.html |
| " | " | " | fit$objf | 116.804 | FOCEi -2LL | " |
| " | " | saem (nBurn=200, nEm=300) | tka / tcl / tv / add.sd | 0.452 / 1.014 / 3.451 / 0.698 | " | " |
| " | " | imp | tka / tcl / tv / add.sd | 0.461 / 1.008 / 3.454 / 0.697 | " | " |
| " | " | " | fit$objf / impObj | 116.832 / 118.133 | FOCEi -2LL / importance-sampling -2LL | " |
| " | " | impmap | tka / tcl / tv / add.sd | 0.461 / 1.007 / 3.454 / 0.697 | " | " |
| " | " | " | fit$objf / impObj | 116.838 / 118.035 | " | " |
| " | " | qrpem | tka / tcl / tv / add.sd | 0.458 / 1.012 / 3.454 / 0.698 | " | " |
| " | " | " | fit$objf / impObj | 116.831 / 118.106 | " | " |
| saemix via babelmixr2 | article built 2026-11-17 | SAEM (nbiter.saemix = c(200L, 100L)) | tka / tcl / tv / add.sd | 0.464 / 1.011 / 3.455 / 0.695 | log/log/log/SD | https://nlmixr2.org/articles/babelmixr2-external-engines.html |
| lme4::nlmer via babelmixr2 | " | Laplace (nAGQ=1) | tka / tcl / tv / add.sd | 0.448 / 1.025 / 3.448 / 0.680 | " | " |
| nlmixr2 (same page) | " | focei | tka / tcl / tv / add.sd | 0.463 / 1.012 / 3.460 / 0.694 | " | " |
| NONMEM via babelmixr2 | | FOCEI | any value | NOT FOUND (page shows the call only; "NONMEM and Monolix cannot run inside a rendered article") | | " |
| Monolix via babelmixr2 | | SAEM | any value | NOT FOUND (same reason) | | " |

Sources disagree slightly for nlmixr2 focei OBJF: 116.8076 (running_nlmixr, linCmt) vs 116.804 (ladder and imp
articles, ODE). Both listed as printed.

### 1b. saemix, published paper (different data encoding and a covariate)

Comets E, Lavenu A, Lavielle M (2017), J Stat Softw 80(3), doi:10.18637/jss.v080.i03, section 4.2; PDF
https://www.jstatsoft.org/index.php/jss/article/download/v080i03/1144 (raw/pdf/saemix_jss.txt lines 981-1215).
Data `theo.saemix` (time-0 rows removed, dose in mg, dummy Sex). Model: ln(ka)=mu1+eta1, ln(V)=mu2+eta2,
ln(CL)=mu3+beta_WT,CL*BW+eta3 (as printed: covariate Weight on CL), independent log-normal, "VAR(eps_ij) = a^2"
(constant/additive error, `a` is an SD). Initial psi0: ka 1, V 20, CL 0.5; covariate row 0.1, 0, -0.01.
transform.par = c(1,1,1) (log-normal). Package version cited in the paper's references: "R package version 2.1".

| software | version | method | parameter | value | scale | source URL |
|---|---|---|---|---|---|---|
| saemix | 2.1 (as cited) | SAEM | ka | 1.5786 (SE 0.2947) | natural, 1/h | JSS URL above |
| " | " | " | V | 31.6605 (SE 1.4322) | natural, L | " |
| " | " | " | CL | 1.5521 (SE 0.9683) | natural, L/h | " |
| " | " | " | beta_Weight(CL) | 0.0082 (SE 0.0089), p 0.18 | coefficient on log scale | " |
| " | " | " | a | 0.7429 (SE 0.0569) | SD, mg/L | " |
| " | " | " | omega2.ka / omega2.V / omega2.CL | 0.368 / 0.017 / 0.065 | var | " |
| " | " | linearisation | -2LL / AIC / BIC | 343.427 / 359.427 / 363.3063 | -2LL as labelled | " |
| " | " | importance sampling | -2LL / AIC / BIC | 344.8205 / 360.8205 / 364.6997 | " | " |
| " | " | Gaussian quadrature | -2LL / AIC / BIC | 344.7868 / 360.7868 / 364.666 | " | " |
| " | " | base model without covariate | LRT p-value | 0.4365312 | | " |
| " | " | importance sampling | logLik | "-172.41 (df=8)" | LL | " |

(Whether saemix -2LL includes the n*log(2pi) constant: NOT FOUND stated in the paper; do not compare it with a NONMEM OFV without checking.)

### 1c. R nlme, Pinheiro and Bates book models on `datasets::Theoph`

Source: CRAN nlme 3.1-172 saved test output `tests/extras/scripts.Rout.save` (re-runs the book's chapter 6 script
under R 4.6.0), https://raw.githubusercontent.com/cran/nlme/master/tests/extras/scripts.Rout.save lines 7070-7140.
Printed with options(digits=3). Model `conc ~ SSfol(Dose, Time, lKe, lKa, lCl)`: first-order absorption 1-cpt,
parameters log ke, log ka, log CL; dose in mg/kg (Theoph), additive (homoscedastic) normal error, ML.
The book itself (Pinheiro and Bates 2000) was not accessible: NOT FOUND as a primary source.

| software | version | method | parameter | value | scale | source URL |
|---|---|---|---|---|---|---|
| nlme | 3.1-172 | ML, fm1Theo.nlme (general positive-definite random effects on lKe, lKa, lCl) | Log-likelihood | -173 | LL | URL above |
| " | " | " | lKe / lKa / lCl | -2.433 / 0.451 / -3.214 | log | " |
| " | " | " | StdDev lKe / lKa / lCl / Residual | 0.131 / 0.638 / 0.251 / 0.682 | SD | " |
| " | " | " | Corr (lKe,lKa) / (lKe,lCl) / (lKa,lCl) | 0.012 / 0.995 / -0.089 | corr | " |
| " | " | ML, fm2Theo.nlme (pdDiag lKe+lKa+lCl) | Log-likelihood | -177 | LL | " |
| " | " | " | lKe / lKa / lCl | -2.455 / 0.466 / -3.227 | log | " |
| " | " | " | StdDev lKe / lKa / lCl / Residual | 1.93e-05 / 0.644 / 0.167 / 0.709 | SD | " |
| " | " | anova | AIC/BIC/logLik fm1, fm3, fm2 | 367/395/-173; 366/383/-177; 368/388/-177 | | " |
| " | " | fm3Theo.nlme (pdDiag lKa+lCl) | fixed effects / SDs | NOT PRINTED in the saved output | | " |
| nlme (Comets 2017) | 3-1.128 | nlme with Sex covariate on lCl | estimates | NOT FOUND (paper shows the nlme/nlmer code for theophylline only; version 3-1.128 is the one cited for its simulation study) | | JSS URL |

### 1d. NONMEM on theophylline

| software | version | method | parameter | value | scale | source URL |
|---|---|---|---|---|---|---|
| NONMEM | 7.3.0 (listing dated 2015-04-28) | FO (#METH: First Order), $PRED model in ctl/theo_nonmem730_pharmpy_lst_echo.ctl | OFV (#OBJV) | 103.963 | NONMEM OFV (no constant) | https://raw.githubusercontent.com/pharmpy/pharmpy/main/tests/testdata/nonmem/modelfit_results/onePROB/oneEST/noSIM/theo.lst |
| " | " | " | TH1 (KA) / TH2 (KE) / TH3 (CL per kg) | 2.81E+00 / 7.79E-02 / 3.62E-02 | natural (additive etas: KA=THETA(1)+ETA(1) etc.) | " |
| " | " | " | OMEGA BLOCK(3) lower triangle | 5.71E+00; 7.56E-03 2.42E-04; -8.48E-02 9.08E-03 5.12E-01 | var/cov | " |
| " | " | " | SIGMA(1,1) | 3.86E-01 | var (additive) | " |
| NONMEM | | FOCEI on the nlmixr2 log-normal model | any | NOT FOUND | | |
| NONMEM (Fidler 2019, Schoemaker 2019) | | | theophylline estimates | NOT FOUND: both papers use simulated data (Fidler: "examplomycin", 2-cpt oral, 40 subjects; Schoemaker: simulated datasets), not Theoph | | https://www.ebi.ac.uk/europepmc/webservices/rest/PMC6765694/fullTextXML ; .../PMC6930853/fullTextXML |
| Monolix | 2016R1 docs | SAEM, theophylline_project (oral1_1cpt_kaVCl, lognormal, omega as SD) | any value | NOT FOUND (page names the project but prints no estimates) | | https://monolix2016.lixoft.com/?p=17078 |

NONMEM theo model (Users Guide THEO example form, as echoed): KA=THETA(1)+ETA(1); KE=THETA(2)+ETA(2);
CL=THETA(3)*W+ETA(3); F=DS*KE*KA/E*D with DS=DOSE*WT; Y=F+EPS(1); THETA bounds (0.1,3,10) (0.008,0.08,0.8)
(0.004,0.04,0.9); OMEGA BLOCK(3) 2 / 0.005 0.0001 / 0.1 0.006 0.4; SIGMA 0.4; $ESTIMATION MAXEVAL=9999 (FO default).

---

## 2. Warfarin

### 2a. PK only (the requested comparison)

| software | version | method | parameter | value | scale | source URL |
|---|---|---|---|---|---|---|
| any (nlmixr2 / NONMEM / Monolix / saemix) on the 32-subject PK-only data with a 1-cpt oral model | | | any | NOT FOUND | | |
| Monolix project for it exists (no estimates): RsmlxDemo1.mlxtran, oral1_1cpt_kaVCl, logNormal ka/V/Cl with `sd=omega_*`, errorModel=constant(a1), initial Cl_pop 0.1, V_pop 5, ka_pop 1, omega_Cl 1, omega_V 0.1, omega_ka 1, a1 1 | Rsmlx 2024.1.0 | SAEM | | NOT FOUND (estimates) | | https://raw.githubusercontent.com/cran/Rsmlx/master/inst/extdata/RsmlxDemo1.mlxtran |

NONMEM PK model with published output (different model: ODE with lag time, allometric weight with fixed exponents,
combined error), DDMoRe PharmML-generated, SAEM; control stream in ctl/warfarin_ddmore_nonmem720_lst_echo.ctl.
Model: CL=exp(log(POP_CL)+0.75 FIX*LOGTWT+ETA1), V=exp(log(POP_V)+1.0 FIX*LOGTWT+ETA2), KA, TLAG log-normal;
W=RUV_ADD+RUV_PROP*IPRED, Y=IPRED+W*EPS(1), SIGMA 1 FIX; OMEGA BLOCK(2) on CL,V (initials given as STANDARD
CORRELATION), diagonal KA, TLAG. Data warfarin_conc.csv (not available in the repo).

| software | version | method | parameter | value | scale | source URL |
|---|---|---|---|---|---|---|
| NONMEM | 7.2.0 | SAEM (NOPRIOR=1, NBURN=4000, NITER=1000) | #OBJV | -462.892 | SAEM objective (not comparable to FOCE OFV) | https://raw.githubusercontent.com/pharmpy/pharmpy/main/tests/testdata/nonmem/modelfit_results/onePROB/oneEST/noSIM/warfarin_ddmore.lst |
| " | " | " | TH1 POP_CL / TH2 POP_V / TH3 POP_KA / TH4 POP_TLAG | 1.33E-01 / 8.15E+00 / 1.79E+00 / 8.75E-01 | natural | " |
| " | " | " | TH5 RUV_PROP / TH6 RUV_ADD | 1.06E-01 / -1.35E-15 | (SD-type, since SIGMA fixed to 1) | " |
| " | " | " | TH7 / TH8 (fixed) | 7.50E-01 / 1.00E+00 | | " |
| " | " | " | OMEGA(1,1) / (2,1) / (2,2) / (3,3) / (4,4) | 6.90E-02 / 8.44E-03 / 1.88E-02 / 9.87E-01 / 9.84E-02 | var/cov | " |
| " | " | " | SIGMA(1,1) | 1.00E+00 | fixed | " |

### 2b. PK/PD joint model (nlmixr2data::warfarin, transit absorption, turnover PCA): published but not PK-only

Model `pk.turnover.emax3` (https://nlmixr2.org/articles/multiple-endpoints.html): ktr, ka, cl, v, ec50, kout, e0
log-normal (exp(t* + eta*)), emax = expit(temax + eta.emax); depot -> gut -> center, effect turnover with
PD = 1 - emax*DCP/(ec50+DCP); `cp ~ prop(prop.err) + add(pkadd.err)`, `effect ~ add(pdadd.err) | pca`. Initials:
tktr log(1), tka log(1), tcl log(0.1), tv log(10), eta.ktr ~ 1, eta.ka ~ 1, eta.cl ~ 2, eta.v ~ 1, prop.err 0.1,
pkadd.err 0.1, temax logit(0.8), tec50 log(0.5), tkout log(0.05), te0 log(100), eta.emax/ec50/kout/e0 ~ .5,
pdadd.err 10. Only the PK rows are listed below; the full PD rows are in raw/web/multiple-endpoints.txt.

| software | version | method | parameter | value | scale | source URL |
|---|---|---|---|---|---|---|
| nlmixr2 | article built 2026-11-17 | saem | OBJF (FOCEi) / AIC / BIC / LL | 1392.341 / 2318.036 / 2397.456 / -1140.018 | as printed | https://nlmixr2.org/articles/multiple-endpoints.html |
| " | " | " | tktr / tka / tcl / tv | 0.151 / -0.0724 / -1.97 / 2.00 | log | " |
| " | " | " | prop.err / pkadd.err | 0.126 / 0.784 | SD (prop: fraction; add: mg/L) | " |
| " | " | " | BSV ktr / ka / cl / v | 69.4 / 50.3 / 26.9 / 20.6 | CV% | " |
| " | " | focei (outer: nlminb) | OBJF / AIC / BIC / LL | 4233.486 / 5159.181 / 5238.601 / -2560.59 | as printed | " |
| " | " | " | tktr / tka / tcl / tv | 0.02223 / 0.02225 / -2.074 / 2.134 | log | " |
| " | " | " | prop.err / pkadd.err | 0.1406 / 0.1240 | SD | " |
| " | " | " | BSV ktr / ka / cl / v | 131.6 / 132.9 / 39.65 / 42.20 | CV% | " |
| NONMEM via babelmixr2 | NONMEM 7.4.3 ("nlmixr² nonmem ver 7.4.3"); babelmixr2 site 0.1.12.9000 | focei; "NONMEM terminated due to rounding errors, but reading into nlmixr2/rxode2 anyway" | OBJF / AIC / BIC / LL | 1326.91 / 2252.605 / 2332.025 / -1107.302 | as printed | https://nlmixr2.github.io/babelmixr2/articles/running-nonmem.html |
| " | " | " | tktr / tka / tcl / tv | 6.24e-7 / -3.01e-6 / -2.00 / 2.05 | log | " |
| " | " | " | prop.err / pkadd.err | 0.0986 / 0.512 | SD | " |
| " | " | " | BSV ktr / ka / cl / v | 86.5 / 86.5 / 28.6 / 22.8 | CV% | " |
| Monolix via babelmixr2 | | SAEM | any | NOT FOUND (fit print shows the model only) | | https://nlmixr2.github.io/babelmixr2/articles/running-monlix.html |

---

## 3. Phenobarbital in neonates (PHENO)

### 3a. NONMEM, Pharmpy example model (proportional error, APGR covariate on V)

Model (ctl/pheno_pharmpy_example.ctl): ADVAN1 TRANS2; TVCL=THETA(1)*WGT; TVV=THETA(2)*WGT;
IF(APGR.LT.5) TVV=TVV*(1+THETA(3)); CL=TVCL*EXP(ETA(1)); V=TVV*EXP(ETA(2)); S1=V; Y=F+F*EPS(1).
Initials THETA (0,0.00469307) (0,1.00916) (-.99,.1); OMEGA 0.0309626, 0.031128 (diagonal); SIGMA 0.0130865.
$ESTIMATION METHOD=1 INTERACTION. Natural-scale thetas, exponential etas, omega/sigma are variances.

| software | version | method | parameter | value | scale | source URL |
|---|---|---|---|---|---|---|
| NONMEM | 7.5.1 (listing dated 27 May 2024) | FOCE with INTERACTION | OBJECTIVE FUNCTION VALUE WITHOUT CONSTANT | 586.27605628520962 | -2LL without n*log(2pi) | https://raw.githubusercontent.com/pharmpy/pharmpy/main/src/pharmpy/internals/example_models/pheno.lst |
| " | " | " | N*LOG(2PI) CONSTANT / OFV WITH CONSTANT | 284.87094529344853 / 871.14700157865809 | | " |
| " | " | " | THETA1 (CL per kg) | 4.69555E-03 (SE 2.09967E-04) | natural, L/h/kg | https://raw.githubusercontent.com/pharmpy/pharmpy/main/src/pharmpy/internals/example_models/pheno.ext |
| " | " | " | THETA2 (V per kg) | 9.84258E-01 (SE 2.68946E-02) | natural, L/kg | " |
| " | " | " | THETA3 (APGR<5 on V) | 1.58920E-01 (SE 8.37555E-02) | fractional change | " |
| " | " | " | OMEGA(1,1) / OMEGA(2,2) | 2.93508E-02 (SE 1.34156E-02) / 2.79060E-02 (SE 7.47591E-03) | var | " |
| " | " | " | SIGMA(1,1) | 1.32410E-02 (SE 2.27991E-03) | var (proportional) | " |
| " | " | " | ETASHRINKSD(%) / ETASHRINKVR(%) | 4.7580E+01 1.3581E+01 / 7.2522E+01 2.5317E+01 | % | pheno.lst |
| " | " | " | EBVSHRINKSD(%) / EPSSHRINKSD(%) / EPSSHRINKVR(%) | 4.7738E+01 1.3692E+01 / 2.1198E+01 / 3.7903E+01 | % | pheno.lst |

(Initial estimates in this model are themselves a previous fit; the .ext iteration-0 OBJ is 587.36644134661617.)

### 3b. nlmixr2 (different model: no weight scaling, no covariate, additive error, correlated etas)

Model (https://nlmixr2.org/articles/addingCovariances.html): tcl <- log(0.008); tv <- log(0.6);
eta.cl + eta.v ~ c(1, 0.01, 1); add.err <- 0.1; cl <- exp(tcl + eta.cl); v <- exp(tv + eta.v); ke <- cl/v;
d/dt(A1) = -ke*A1; cp = A1/v; cp ~ add(add.err). Data `pheno_sd`.

| software | version | method | parameter | value | scale | source URL |
|---|---|---|---|---|---|---|
| nlmixr2 | article built 2026-11-17 | saem | OBJF (FOCEi) / AIC / BIC / LL | 688.7367 / 985.6076 / 1003.868 / -486.8038 | as printed | https://nlmixr2.org/articles/addingCovariances.html |
| " | " | " | tcl / tv | -5.00 (SE 0.0663) / 0.347 (SE 0.0530) | log | " |
| " | " | " | add.err | 2.78 (SE printed as 6.95e-310) | SD | " |
| " | " | " | BSV cl / v | 51.8 / 41.6 | CV% | " |
| " | " | " | cor:eta.v,eta.cl | 0.962 | corr | " |
| NONMEM / Monolix / saemix | | | same model | NOT FOUND | | |
| NONMEM Users Guide PHENO results (Boeckmann et al.) | | | any | NOT FOUND (nonmem.iconplc.com returns 401) | | |

---

## 4. Optional: IV two-compartment (simulated), Bauer 2019 NONMEM Tutorial Part I, supplement 1, run 402

Model (ctl/bauer2019_402_iv2cpt.ctl): ADVAN3 TRANS4, V1, CL, V2, Q each THETA*EXP(ETA), diagonal OMEGA,
Y=F*(1+EPS(1)) (proportional), $ESTIMATION METHOD=1 INTER. Initials THETA (0,9.8) (0,3.7) (0,8.6) (0,31);
OMEGA 0.02 x4; SIGMA 0.02. Data data/bauer2019_402_iv2cpt.csv. NONMEM version not stated in the .ext (NOT FOUND).

| software | version | method | parameter | value | scale | source URL |
|---|---|---|---|---|---|---|
| NONMEM | not stated | FOCEI | OBJ | 196.008341625908 | NONMEM OFV | https://raw.githubusercontent.com/nlmixr2/nonmem2rx/main/inst/mods/bauer_2019_cptpsp_tutorial_1/supp1/402.ext |
| " | " | " | THETA1 V1 / THETA2 CL / THETA3 V2 / THETA4 Q | 9.760346E+00 / 3.876825E+00 / 3.081783E+01 / 8.773851E+00 | natural | " |
| " | " | " | SE of the above | 2.430660E-01 / 1.070020E-01 / 1.283077E+00 / 2.729691E-01 | | " |
| " | " | " | SIGMA(1,1) | 8.841256E-03 (SE 6.588800E-04) | var | " |
| " | " | " | OMEGA(1,1) / (2,2) / (3,3) / (4,4) | 1.486943E-02 / 1.997162E-02 / 2.918796E-02 / 2.318324E-02 | var | " |

