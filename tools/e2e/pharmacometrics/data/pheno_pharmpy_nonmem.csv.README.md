# pheno_pharmpy_nonmem.csv
Source URL: https://raw.githubusercontent.com/pharmpy/pharmpy/main/src/pharmpy/internals/example_models/pheno.dta
(whitespace NONMEM data file; leading spaces stripped, runs of spaces converted to commas). The original pheno.dta and
pheno.datainfo are in raw/. Licence: Pharmpy is LGPL-3.0-or-later (LICENSE, LICENSE.LESSER in the repo).
This is the NONMEM PHENO example (Grasela and Donn 1985; NONMEM Users Guide). 59 neonates, 744 records
(155 observations, the rest doses). Columns (from pheno.datainfo): ID, TIME (h), AMT (dose, datainfo unit "mg";
nlmixr2data Rd says ug/kg), WGT (body weight, kg), APGR (5-minute Apgar score, 1-10), DV (phenobarbital
concentration, datainfo unit "mg/l"), FA1, FA2 (indicator columns; FA1 = 1 on dose rows).
nlmixr2data `pheno_sd` (ID TIME AMT WT APGR DV MDV EVID): NOT FOUND as CSV (only .rda).
Also saved: phenobarb_nlme_Rdatasets.csv (R nlme::Phenobarb; https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/nlme/Phenobarb.csv;
columns rownames, Subject, Wt (kg), Apgar, ApgarInd, time (hr), dose (ug/kg), conc (nlme Rd prints "phenobarbital concentration in the serum (ug/L)" while nlmixr2data says ug/mL); nlme 3.1-172 is GPL (>= 2)).
