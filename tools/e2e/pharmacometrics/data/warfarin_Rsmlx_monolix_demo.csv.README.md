# warfarin_Rsmlx_monolix_demo.csv
Source URL: https://raw.githubusercontent.com/cran/Rsmlx/master/inst/extdata/warfarin_data.csv (CRAN mirror, Rsmlx 2024.1.0;
Rsmlx Rd says source is the Monolix demos). Byte copy. Licence: Rsmlx is BSD_2_clause + file LICENSE.
Columns: id, time (h), amt (mg, on dose rows; "." otherwise), dv (observation; "." on dose rows), dvid (Rd does not define it; counts 283 x dvid 1 and 232 x dvid 2 equal the nlmixr2 vignette summary "cp :283, pca:232", so 1 = warfarin
concentration, mg/L; 2 = PCA, prothrombin complex activity), wt (kg), sex (1/0), age (yr). 32 subjects, PK + PD.
PK part = rows with dvid 1. The matching Monolix project (PK only, 1-cpt oral, constant error) is
https://raw.githubusercontent.com/cran/Rsmlx/master/inst/extdata/RsmlxDemo1.mlxtran (saved in raw/).
NOTE: nlmixr2data `warfarin` (519 rows, id 1-33, columns id time amt dv dvid evid wt age sex; from Funaki, Holford,
Fujita PAGJA 2018) is NOT FOUND as CSV (only .rda); it is a different encoding of the same O'Reilly study and its
Rd states "519 rows" while the multiple-endpoints vignette summary counts 283 cp + 232 pca = 515 records.
