# theoph_Rdatasets.csv
Source URL: https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/datasets/Theoph.csv
(Rdatasets mirror of R `datasets::Theoph`, downloaded 2026-11-29, byte-for-byte copy.)
Licence note: part of base R (`datasets` package, R is GPL-2 | GPL-3). Original data: Boeckmann, Sheiner and Beal (1994), NONMEM Users Guide Part V.
Rows: 132 observation rows (12 subjects x 11 times), no separate dose rows.
Columns: rownames (row index), Subject (1-12; R ordered factor), Wt (body weight, kg), Dose (oral dose, mg/kg),
Time (h since dose), conc (theophylline concentration, mg/L). Time-0 concentrations are non-zero for some subjects (kept).
nlmixr2data `theo_sd` (ID, TIME, DV, AMT, EVID, CMT, WT; 144 rows = 132 obs + 12 doses): NOT FOUND as CSV
(only data/theo_sd.rda in https://github.com/nlmixr2/nlmixr2data). Not reconstructed: its Rd
(https://github.com/nlmixr2/nlmixr2data/blob/main/R/data_theo_sd.R) gives AMT as "Dose Amount (mg)" and EVID as
"rxode2/nlmixr2 event ID" but does not state the Dose*Wt rule or the CMT coding, and running code was out of scope.
