# Provenance of the false-alarm probabilities of a Lomb-Scargle peak

What `ls_bootstrap.mojo` and `ls_fap_point` of `lombscargle.mojo` were written from. The stages, the blocks and the fold
orders are Mojolearn's own. No source code was copied, and no Modular source was read (`docs/MODULAR_LICENSE_REVIEW.md`;
`AGENTS.md`, "Modular MAX licensing").

| What | Source |
| --- | --- |
| The closed forms for the normalizations 'standard', 'model', 'log' and 'psd' | R. V. Baluev, "Assessing the statistical significance of periodogram peaks", *MNRAS* 385, 1279 (2008), Table 1 and equations 5 and 6 |
| The names and defaults of the arguments, the constant in front of each form, the bootstrap's frequency grid, and what a peak that is no number counts as | The behaviour of astropy 8.0.3 (`astropy/timeseries/periodograms/lombscargle`), BSD-3-Clause, read for behaviour only |
