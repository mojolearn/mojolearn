# Which parameters a test passes at a value of its own

Written by `python3 tools/ops/parameter_coverage.py` from the schema and the tests; every run writes it whole. What the words
mean is in that file's note; `parameter_coverage.tsv` has a line per parameter with a test that passes it.

| family | parameters | covered | uncovered | uncovered word | uncovered number | uncovered boolean | uncovered array | uncovered object | refused | default | never | not counted |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all | 34698 | 28673 | 6025 | 446 | 2470 | 1187 | 1740 | 182 | 238 | 94 | 5693 | 6967 |
| nn_session | 1168 | 886 | 282 | 29 | 136 | 78 | 33 | 6 | 3 | 19 | 260 | 2 |
| sequence | 351 | 183 | 168 | 7 | 42 | 22 | 83 | 14 | 3 | 0 | 165 | 15 |
| (made) | 273 | 124 | 149 | 11 | 53 | 48 | 5 | 32 | 1 | 4 | 144 | 62 |
| functions/ndimage_filters | 225 | 92 | 133 | 0 | 73 | 0 | 60 | 0 | 1 | 0 | 132 | 29 |
| nn_sequential | 422 | 294 | 128 | 15 | 47 | 45 | 12 | 9 | 2 | 1 | 125 | 13 |
| lm_causal | 209 | 92 | 117 | 25 | 67 | 13 | 8 | 4 | 6 | 1 | 110 | 18 |
| functions/special_more | 318 | 215 | 103 | 0 | 1 | 6 | 96 | 0 | 0 | 1 | 102 | 131 |
| nn_optim | 517 | 420 | 97 | 0 | 49 | 19 | 13 | 16 | 0 | 0 | 97 | 81 |
| xdecomp | 360 | 264 | 96 | 3 | 44 | 27 | 21 | 1 | 1 | 4 | 91 | 45 |
| xlinear | 320 | 230 | 90 | 3 | 41 | 26 | 20 | 0 | 2 | 2 | 86 | 38 |
| functions/optimize_older | 143 | 63 | 80 | 0 | 62 | 10 | 7 | 1 | 2 | 0 | 78 | 58 |
| functions/signal_systems | 197 | 121 | 76 | 0 | 5 | 1 | 70 | 0 | 2 | 0 | 74 | 24 |
| functions/special_elementwise | 148 | 73 | 75 | 0 | 0 | 1 | 74 | 0 | 1 | 0 | 74 | 83 |
| functions/fft | 120 | 46 | 74 | 10 | 19 | 23 | 22 | 0 | 4 | 2 | 68 | 34 |
| functions/sindy | 191 | 124 | 67 | 0 | 26 | 18 | 23 | 0 | 0 | 2 | 65 | 56 |
| survx | 167 | 104 | 63 | 2 | 21 | 7 | 29 | 4 | 1 | 1 | 61 | 13 |
| functions/linalg | 190 | 128 | 62 | 0 | 7 | 54 | 1 | 0 | 3 | 0 | 59 | 53 |
| nn_scvi | 104 | 42 | 62 | 1 | 13 | 8 | 16 | 24 | 1 | 1 | 60 | 3 |
| nlme | 101 | 40 | 61 | 4 | 31 | 3 | 23 | 0 | 1 | 0 | 60 | 18 |
| functions/optimize_names | 108 | 54 | 54 | 0 | 52 | 2 | 0 | 0 | 1 | 0 | 53 | 42 |
| prep | 238 | 184 | 54 | 2 | 10 | 16 | 26 | 0 | 2 | 1 | 51 | 28 |
| feature_extraction_text | 100 | 48 | 52 | 21 | 6 | 12 | 13 | 0 | 3 | 0 | 49 | 13 |
| functions/odr | 117 | 65 | 52 | 0 | 16 | 0 | 32 | 4 | 1 | 0 | 51 | 36 |
| tree | 134 | 82 | 52 | 8 | 18 | 18 | 8 | 0 | 0 | 1 | 51 | 8 |
| forecast_x | 173 | 122 | 51 | 2 | 37 | 6 | 6 | 0 | 4 | 2 | 45 | 19 |
| functions/manifoldopt | 179 | 128 | 51 | 0 | 47 | 0 | 4 | 0 | 1 | 0 | 50 | 62 |
| functions/sparse_linalg_solvers | 165 | 114 | 51 | 0 | 33 | 0 | 18 | 0 | 2 | 0 | 49 | 30 |
| sgd | 183 | 132 | 51 | 4 | 20 | 9 | 18 | 0 | 0 | 1 | 50 | 11 |
| split | 147 | 96 | 51 | 0 | 10 | 0 | 41 | 0 | 1 | 0 | 50 | 16 |
| functions/integrate_solvers | 106 | 59 | 47 | 0 | 36 | 6 | 5 | 0 | 0 | 0 | 47 | 19 |
| functions/verify_commands | 59 | 12 | 47 | 32 | 3 | 12 | 0 | 0 | 4 | 0 | 43 | 0 |
| functions/dmd | 160 | 115 | 45 | 0 | 33 | 11 | 1 | 0 | 2 | 0 | 43 | 46 |
| functions/metrics | 322 | 277 | 45 | 9 | 17 | 3 | 16 | 0 | 2 | 2 | 41 | 135 |
| functions/fft_real | 82 | 38 | 44 | 6 | 22 | 16 | 0 | 0 | 1 | 0 | 43 | 13 |
| functions/special_elementwise_bessel | 77 | 34 | 43 | 0 | 0 | 0 | 43 | 0 | 0 | 0 | 43 | 44 |
| neighbors | 189 | 147 | 42 | 3 | 30 | 2 | 5 | 2 | 0 | 3 | 39 | 9 |
| xcluster | 169 | 127 | 42 | 3 | 22 | 5 | 12 | 0 | 1 | 0 | 41 | 18 |
| functions/fem | 107 | 66 | 41 | 12 | 14 | 0 | 12 | 3 | 2 | 1 | 38 | 14 |
| functions/special_distribution | 87 | 46 | 41 | 0 | 0 | 0 | 41 | 0 | 0 | 0 | 41 | 43 |
| nn_schedule | 146 | 108 | 38 | 0 | 35 | 0 | 0 | 3 | 2 | 2 | 34 | 3 |
| functions/spatial_kdtree | 67 | 30 | 37 | 0 | 18 | 19 | 0 | 0 | 1 | 0 | 36 | 6 |
| kernel_svm | 94 | 57 | 37 | 3 | 20 | 8 | 6 | 0 | 0 | 1 | 36 | 8 |
| conformal | 73 | 37 | 36 | 3 | 8 | 8 | 7 | 10 | 1 | 1 | 34 | 5 |
| geostat | 112 | 76 | 36 | 5 | 12 | 13 | 6 | 0 | 1 | 1 | 34 | 14 |
| xneighbors | 148 | 112 | 36 | 1 | 15 | 8 | 11 | 1 | 6 | 1 | 29 | 21 |
| ensemble_search | 105 | 70 | 35 | 5 | 14 | 6 | 7 | 3 | 0 | 0 | 35 | 4 |
| functions/infer | 162 | 127 | 35 | 5 | 16 | 2 | 12 | 0 | 3 | 0 | 32 | 24 |
| functions/ndimage | 77 | 42 | 35 | 0 | 13 | 7 | 15 | 0 | 3 | 0 | 32 | 22 |
| functions/special | 62 | 27 | 35 | 0 | 0 | 0 | 35 | 0 | 0 | 0 | 35 | 38 |
| functions/special_orthogonal | 90 | 55 | 35 | 0 | 0 | 5 | 30 | 0 | 0 | 0 | 35 | 38 |
| ensemble_select | 104 | 70 | 34 | 1 | 13 | 7 | 12 | 1 | 1 | 0 | 33 | 5 |
| functions/special_kelvin | 56 | 22 | 34 | 0 | 0 | 0 | 34 | 0 | 0 | 0 | 34 | 36 |
| functions/special_tails | 81 | 47 | 34 | 0 | 0 | 0 | 34 | 0 | 0 | 0 | 34 | 36 |
| functions/cluster | 92 | 59 | 33 | 2 | 19 | 9 | 3 | 0 | 1 | 3 | 29 | 13 |
| functions/fftpack_real | 49 | 16 | 33 | 8 | 17 | 8 | 0 | 0 | 0 | 0 | 33 | 9 |
| functions/linalg_matrix | 124 | 91 | 33 | 1 | 7 | 25 | 0 | 0 | 4 | 0 | 29 | 33 |
| functions/signal_more | 162 | 129 | 33 | 0 | 21 | 1 | 11 | 0 | 5 | 0 | 28 | 31 |
| nn_cnn_layers | 195 | 162 | 33 | 1 | 4 | 11 | 17 | 0 | 1 | 0 | 32 | 34 |
| covariance | 72 | 41 | 31 | 6 | 6 | 19 | 0 | 0 | 0 | 0 | 31 | 12 |
| ensemble_vote | 127 | 96 | 31 | 0 | 10 | 1 | 20 | 0 | 1 | 0 | 30 | 16 |
| nn_blocks | 174 | 143 | 31 | 4 | 7 | 13 | 3 | 4 | 1 | 0 | 30 | 15 |
| causal | 147 | 117 | 30 | 1 | 26 | 3 | 0 | 0 | 1 | 0 | 29 | 13 |
| gbdt | 235 | 205 | 30 | 5 | 17 | 0 | 8 | 0 | 7 | 0 | 23 | 18 |
| functions/control_trajectory | 75 | 46 | 29 | 0 | 20 | 1 | 6 | 2 | 0 | 0 | 29 | 5 |
| functions/interpolate_splines | 113 | 84 | 29 | 0 | 17 | 5 | 7 | 0 | 2 | 0 | 27 | 17 |
| functions/signal | 202 | 173 | 29 | 2 | 23 | 4 | 0 | 0 | 2 | 0 | 27 | 38 |
| functions/sparse_arrays | 614 | 585 | 29 | 7 | 0 | 16 | 6 | 0 | 0 | 0 | 29 | 73 |
| survival | 75 | 46 | 29 | 5 | 2 | 5 | 17 | 0 | 1 | 0 | 28 | 2 |
| forecast_seq | 117 | 89 | 28 | 4 | 15 | 9 | 0 | 0 | 1 | 0 | 27 | 12 |
| functions/fft_hermitian | 32 | 4 | 28 | 4 | 4 | 8 | 12 | 0 | 0 | 0 | 28 | 8 |
| functions/astro | 180 | 153 | 27 | 0 | 15 | 6 | 6 | 0 | 4 | 0 | 23 | 56 |
| functions/optimize_global | 77 | 50 | 27 | 0 | 23 | 1 | 3 | 0 | 2 | 0 | 25 | 29 |
| pls | 71 | 44 | 27 | 0 | 5 | 13 | 9 | 0 | 3 | 0 | 24 | 8 |
| functions/decomposition_module | 83 | 57 | 26 | 0 | 11 | 14 | 1 | 0 | 0 | 0 | 26 | 11 |
| functions/metrics_pairwise | 52 | 26 | 26 | 2 | 7 | 2 | 14 | 1 | 2 | 0 | 24 | 8 |
| functions/model_selection_cv | 76 | 50 | 26 | 0 | 17 | 1 | 4 | 4 | 0 | 0 | 26 | 6 |
| functions/signal_extra | 119 | 93 | 26 | 1 | 19 | 3 | 3 | 0 | 1 | 0 | 25 | 30 |
| functions/special_wave | 67 | 41 | 26 | 0 | 0 | 0 | 26 | 0 | 0 | 0 | 26 | 27 |
| functions/cde | 127 | 102 | 25 | 0 | 11 | 1 | 13 | 0 | 0 | 0 | 25 | 35 |
| functions/chem | 57 | 32 | 25 | 0 | 2 | 0 | 23 | 0 | 1 | 0 | 24 | 5 |
| functions/datasets | 116 | 91 | 25 | 0 | 22 | 3 | 0 | 0 | 1 | 0 | 24 | 20 |
| functions/linear_model | 74 | 49 | 25 | 1 | 10 | 14 | 0 | 0 | 0 | 0 | 25 | 5 |
| forest | 98 | 74 | 24 | 2 | 19 | 0 | 3 | 0 | 1 | 0 | 23 | 6 |
| functions/linalg_structured | 94 | 70 | 24 | 1 | 5 | 18 | 0 | 0 | 1 | 0 | 23 | 31 |
| cluster_ext | 94 | 71 | 23 | 2 | 8 | 11 | 1 | 1 | 1 | 0 | 22 | 9 |
| functions/interpolate_surfaces | 137 | 115 | 22 | 0 | 14 | 0 | 8 | 0 | 3 | 0 | 19 | 16 |
| functions/signal_cross | 46 | 24 | 22 | 1 | 17 | 2 | 2 | 0 | 3 | 0 | 19 | 5 |
| functions/signal_window_functions | 62 | 40 | 22 | 0 | 0 | 22 | 0 | 0 | 0 | 0 | 22 | 24 |
| functions/special_elliptic | 46 | 24 | 22 | 0 | 0 | 0 | 22 | 0 | 0 | 0 | 22 | 22 |
| functions/special_bessel_more | 78 | 57 | 21 | 0 | 5 | 0 | 16 | 0 | 0 | 1 | 20 | 36 |
| nn_layers | 53 | 32 | 21 | 3 | 10 | 4 | 1 | 3 | 1 | 0 | 20 | 9 |
| statespace | 106 | 85 | 21 | 2 | 7 | 6 | 6 | 0 | 1 | 0 | 20 | 12 |
| copula | 57 | 37 | 20 | 0 | 3 | 0 | 17 | 0 | 2 | 0 | 18 | 11 |
| functions/integrate_quad | 113 | 93 | 20 | 1 | 16 | 0 | 2 | 1 | 1 | 0 | 19 | 17 |
| functions/optimize_scalar | 48 | 28 | 20 | 0 | 14 | 4 | 0 | 2 | 2 | 0 | 18 | 10 |
| functions/portfolio_cvar | 47 | 27 | 20 | 0 | 4 | 4 | 12 | 0 | 1 | 0 | 19 | 0 |
| multitask | 68 | 48 | 20 | 0 | 8 | 5 | 7 | 0 | 0 | 2 | 18 | 8 |
| functions/signal_short_time | 93 | 74 | 19 | 0 | 15 | 2 | 2 | 0 | 1 | 0 | 18 | 16 |
| dart | 56 | 38 | 18 | 0 | 14 | 2 | 2 | 0 | 1 | 0 | 17 | 4 |
| extra_trees | 90 | 72 | 18 | 2 | 11 | 0 | 5 | 0 | 0 | 0 | 18 | 6 |
| functions/cvxlayers | 56 | 38 | 18 | 0 | 12 | 0 | 6 | 0 | 0 | 0 | 18 | 8 |
| functions/differentiate | 49 | 31 | 18 | 0 | 9 | 0 | 5 | 4 | 2 | 0 | 16 | 12 |
| functions/fftpack_transforms | 30 | 12 | 18 | 0 | 6 | 6 | 6 | 0 | 0 | 0 | 18 | 9 |
| functions/preprocessing | 46 | 28 | 18 | 0 | 2 | 15 | 1 | 0 | 0 | 0 | 18 | 10 |
| meta_more | 107 | 89 | 18 | 1 | 6 | 3 | 8 | 0 | 0 | 0 | 18 | 16 |
| naive_bayes | 91 | 73 | 18 | 0 | 0 | 7 | 11 | 0 | 0 | 0 | 18 | 6 |
| functions/array_stats | 50 | 33 | 17 | 0 | 0 | 10 | 7 | 0 | 0 | 0 | 17 | 0 |
| functions/bayesopt | 171 | 154 | 17 | 0 | 7 | 7 | 3 | 0 | 0 | 0 | 17 | 60 |
| functions/control | 112 | 95 | 17 | 0 | 5 | 0 | 12 | 0 | 1 | 0 | 16 | 17 |
| functions/manifold | 44 | 27 | 17 | 2 | 12 | 3 | 0 | 0 | 0 | 1 | 16 | 5 |
| functions/sensitivity_analyze | 90 | 73 | 17 | 0 | 17 | 0 | 0 | 0 | 0 | 0 | 17 | 26 |
| mixedmodels | 66 | 49 | 17 | 1 | 7 | 2 | 4 | 3 | 2 | 0 | 15 | 7 |
| randstream | 110 | 93 | 17 | 6 | 9 | 2 | 0 | 0 | 5 | 1 | 11 | 12 |
| select | 68 | 51 | 17 | 4 | 0 | 6 | 7 | 0 | 0 | 4 | 13 | 7 |
| compose | 40 | 24 | 16 | 0 | 4 | 6 | 5 | 1 | 0 | 0 | 16 | 2 |
| functions/ot_da | 56 | 40 | 16 | 6 | 6 | 0 | 4 | 0 | 0 | 0 | 16 | 19 |
| functions/signal_filters | 179 | 163 | 16 | 4 | 11 | 1 | 0 | 0 | 0 | 0 | 16 | 43 |
| functions/spatial_transform | 102 | 86 | 16 | 1 | 0 | 10 | 5 | 0 | 0 | 0 | 16 | 44 |
| functions/tree | 23 | 7 | 16 | 2 | 5 | 6 | 3 | 0 | 0 | 0 | 16 | 0 |
| functions/datasets_svmlight | 23 | 8 | 15 | 5 | 6 | 3 | 1 | 0 | 0 | 0 | 15 | 0 |
| functions/scorecard | 76 | 61 | 15 | 1 | 10 | 4 | 0 | 0 | 0 | 2 | 13 | 11 |
| functions/signal_samples | 89 | 74 | 15 | 0 | 9 | 6 | 0 | 0 | 0 | 0 | 15 | 22 |
| lm_byte | 75 | 60 | 15 | 0 | 4 | 7 | 4 | 0 | 0 | 2 | 13 | 6 |
| ensemble_boost | 81 | 67 | 14 | 0 | 6 | 2 | 6 | 0 | 1 | 1 | 12 | 8 |
| functions/check | 20 | 6 | 14 | 4 | 1 | 3 | 5 | 1 | 0 | 0 | 14 | 0 |
| functions/geostat | 26 | 12 | 14 | 3 | 6 | 3 | 2 | 0 | 1 | 0 | 13 | 2 |
| functions/ndimage_callables | 52 | 38 | 14 | 0 | 6 | 1 | 7 | 0 | 1 | 0 | 13 | 10 |
| functions/neuralops | 101 | 87 | 14 | 2 | 5 | 5 | 2 | 0 | 1 | 1 | 12 | 16 |
| functions/sparse_construct | 84 | 70 | 14 | 11 | 2 | 1 | 0 | 0 | 0 | 0 | 14 | 24 |
| robust_linear | 31 | 17 | 14 | 1 | 9 | 1 | 3 | 0 | 0 | 1 | 13 | 6 |
| biomed | 33 | 20 | 13 | 0 | 11 | 2 | 0 | 0 | 0 | 0 | 13 | 4 |
| functions/optimize | 73 | 60 | 13 | 0 | 9 | 2 | 1 | 1 | 10 | 0 | 3 | 15 |
| functions/pce | 108 | 95 | 13 | 0 | 2 | 2 | 9 | 0 | 0 | 0 | 13 | 39 |
| functions/portfolio | 35 | 22 | 13 | 0 | 13 | 0 | 0 | 0 | 3 | 0 | 10 | 8 |
| functions/signal_spectral | 46 | 33 | 13 | 2 | 7 | 3 | 1 | 0 | 0 | 0 | 13 | 5 |
| gp_kernels | 118 | 105 | 13 | 0 | 0 | 7 | 6 | 0 | 4 | 0 | 9 | 0 |
| seqmc | 89 | 76 | 13 | 3 | 3 | 2 | 5 | 0 | 1 | 2 | 10 | 4 |
| bayes | 50 | 38 | 12 | 0 | 6 | 4 | 2 | 0 | 0 | 1 | 11 | 2 |
| cross_vendor | 34 | 22 | 12 | 3 | 2 | 3 | 2 | 2 | 0 | 0 | 12 | 2 |
| explain | 46 | 34 | 12 | 1 | 3 | 6 | 2 | 0 | 0 | 0 | 12 | 8 |
| functions/biomed_survival | 54 | 42 | 12 | 3 | 1 | 2 | 6 | 0 | 0 | 1 | 11 | 0 |
| functions/optimize_tools | 54 | 42 | 12 | 0 | 8 | 1 | 2 | 1 | 1 | 0 | 11 | 22 |
| functions/special_orthopoly | 84 | 72 | 12 | 0 | 0 | 12 | 0 | 0 | 0 | 0 | 12 | 37 |
| linear_svm | 46 | 34 | 12 | 3 | 8 | 0 | 1 | 0 | 3 | 0 | 9 | 2 |
| lm_tokenizer | 44 | 32 | 12 | 5 | 3 | 0 | 4 | 0 | 1 | 0 | 11 | 5 |
| functions/image | 32 | 21 | 11 | 0 | 5 | 5 | 1 | 0 | 2 | 0 | 9 | 6 |
| functions/interpolate_functions | 65 | 54 | 11 | 0 | 8 | 3 | 0 | 0 | 0 | 0 | 11 | 14 |
| functions/io | 41 | 30 | 11 | 0 | 0 | 5 | 6 | 0 | 0 | 0 | 11 | 11 |
| functions/ndimage_fourier | 20 | 9 | 11 | 0 | 7 | 0 | 4 | 0 | 0 | 0 | 11 | 4 |
| functions/optimize_lsq | 37 | 26 | 11 | 1 | 9 | 1 | 0 | 0 | 1 | 0 | 10 | 14 |
| logistic | 46 | 35 | 11 | 0 | 8 | 1 | 2 | 0 | 2 | 0 | 9 | 4 |
| functions/hierarchy_trees | 52 | 42 | 10 | 2 | 1 | 5 | 2 | 0 | 4 | 0 | 6 | 30 |
| functions/integrate_ivp | 39 | 29 | 10 | 0 | 10 | 0 | 0 | 0 | 4 | 0 | 6 | 8 |
| functions/interpolate_curves | 32 | 22 | 10 | 0 | 8 | 0 | 2 | 0 | 1 | 0 | 9 | 3 |
| functions/ndimage_binary | 19 | 9 | 10 | 0 | 6 | 0 | 4 | 0 | 0 | 0 | 10 | 3 |
| functions/optimize_root | 28 | 18 | 10 | 0 | 5 | 2 | 2 | 1 | 1 | 0 | 9 | 9 |
| functions/pharmadev | 59 | 49 | 10 | 0 | 9 | 1 | 0 | 0 | 1 | 0 | 9 | 7 |
| manifold | 48 | 38 | 10 | 0 | 5 | 2 | 1 | 2 | 2 | 0 | 8 | 16 |
| pipeline | 28 | 18 | 10 | 2 | 1 | 3 | 4 | 0 | 1 | 0 | 9 | 1 |
| functions/covariance | 27 | 18 | 9 | 0 | 6 | 3 | 0 | 0 | 2 | 0 | 7 | 3 |
| functions/dae | 47 | 38 | 9 | 0 | 7 | 0 | 2 | 0 | 0 | 0 | 9 | 8 |
| functions/interpolate_fields | 65 | 56 | 9 | 0 | 7 | 1 | 1 | 0 | 0 | 0 | 9 | 14 |
| functions/pde_backward | 37 | 28 | 9 | 2 | 6 | 0 | 1 | 0 | 0 | 0 | 9 | 3 |
| functions/sde | 41 | 32 | 9 | 0 | 7 | 2 | 0 | 0 | 0 | 0 | 9 | 6 |
| graph | 54 | 45 | 9 | 0 | 8 | 1 | 0 | 0 | 1 | 2 | 6 | 11 |
| functions/catalog | 35 | 27 | 8 | 7 | 0 | 1 | 0 | 0 | 1 | 0 | 7 | 3 |
| functions/cluster_vq | 19 | 11 | 8 | 0 | 8 | 0 | 0 | 0 | 0 | 0 | 8 | 4 |
| functions/dde | 33 | 25 | 8 | 0 | 4 | 0 | 3 | 1 | 0 | 1 | 7 | 4 |
| functions/fftpack | 40 | 32 | 8 | 0 | 6 | 2 | 0 | 0 | 0 | 0 | 8 | 13 |
| functions/sparse_linalg_multigrid | 44 | 36 | 8 | 0 | 8 | 0 | 0 | 0 | 0 | 1 | 7 | 10 |
| functions/special_hypergeometric | 20 | 12 | 8 | 0 | 0 | 0 | 8 | 0 | 0 | 0 | 8 | 8 |
| functions/survival | 43 | 35 | 8 | 0 | 5 | 0 | 3 | 0 | 0 | 0 | 8 | 8 |
| mlp | 70 | 62 | 8 | 0 | 5 | 1 | 2 | 0 | 0 | 0 | 8 | 6 |
| functions/biomed_survival_path | 15 | 8 | 7 | 1 | 3 | 0 | 3 | 0 | 0 | 0 | 7 | 0 |
| functions/csgraph | 27 | 20 | 7 | 1 | 6 | 0 | 0 | 0 | 0 | 0 | 7 | 11 |
| functions/csgraph_more | 31 | 24 | 7 | 0 | 7 | 0 | 0 | 0 | 0 | 0 | 7 | 8 |
| functions/interpolate_objects | 77 | 70 | 7 | 0 | 4 | 3 | 0 | 0 | 0 | 0 | 7 | 18 |
| functions/linear_model_omp | 17 | 10 | 7 | 1 | 1 | 5 | 0 | 0 | 0 | 0 | 7 | 4 |
| functions/neighbors | 19 | 12 | 7 | 1 | 4 | 2 | 0 | 0 | 1 | 0 | 6 | 6 |
| functions/nn_init | 46 | 39 | 7 | 1 | 6 | 0 | 0 | 0 | 3 | 0 | 4 | 14 |
| functions/optimize_elementwise | 36 | 29 | 7 | 0 | 0 | 0 | 6 | 1 | 2 | 0 | 5 | 12 |
| functions/pharmacometrics | 55 | 48 | 7 | 1 | 6 | 0 | 0 | 0 | 0 | 0 | 7 | 6 |
| functions/spatial_vectors | 61 | 54 | 7 | 0 | 0 | 0 | 7 | 0 | 0 | 0 | 7 | 19 |
| functions/special_legendre | 41 | 34 | 7 | 0 | 3 | 1 | 3 | 0 | 0 | 0 | 7 | 10 |
| nn_graph_layers | 75 | 68 | 7 | 0 | 2 | 3 | 2 | 0 | 0 | 0 | 7 | 11 |
| single_cell_data | 27 | 20 | 7 | 1 | 3 | 1 | 2 | 0 | 0 | 0 | 7 | 0 |
| spectral | 39 | 32 | 7 | 1 | 3 | 2 | 1 | 0 | 0 | 0 | 7 | 0 |
| trees_extra | 22 | 15 | 7 | 0 | 5 | 0 | 2 | 0 | 0 | 0 | 7 | 2 |
| tsne | 22 | 15 | 7 | 0 | 5 | 0 | 1 | 1 | 1 | 0 | 6 | 2 |
| csp | 37 | 31 | 6 | 2 | 0 | 2 | 0 | 2 | 0 | 0 | 6 | 9 |
| forecast | 31 | 25 | 6 | 0 | 3 | 1 | 2 | 0 | 0 | 1 | 5 | 7 |
| functions/csgraph_forms | 37 | 31 | 6 | 0 | 0 | 6 | 0 | 0 | 0 | 0 | 6 | 12 |
| functions/integrate_ode | 43 | 37 | 6 | 0 | 6 | 0 | 0 | 0 | 0 | 0 | 6 | 13 |
| functions/interpolate_backward | 22 | 16 | 6 | 0 | 4 | 1 | 1 | 0 | 0 | 0 | 6 | 3 |
| functions/io_records | 16 | 10 | 6 | 0 | 0 | 2 | 4 | 0 | 0 | 0 | 6 | 4 |
| functions/ndimage_distance | 19 | 13 | 6 | 0 | 0 | 2 | 4 | 0 | 0 | 0 | 6 | 3 |
| functions/ndimage_geometry | 16 | 10 | 6 | 1 | 1 | 2 | 2 | 0 | 0 | 0 | 6 | 2 |
| functions/sparse_linalg_direct | 46 | 40 | 6 | 0 | 3 | 3 | 0 | 0 | 1 | 0 | 5 | 13 |
| functions/spatial | 18 | 12 | 6 | 0 | 1 | 1 | 4 | 0 | 0 | 0 | 6 | 3 |
| hierarchy | 42 | 36 | 6 | 2 | 0 | 0 | 4 | 0 | 0 | 0 | 6 | 0 |
| kmeans | 24 | 18 | 6 | 1 | 1 | 1 | 3 | 0 | 0 | 0 | 6 | 2 |
| omp | 22 | 16 | 6 | 1 | 2 | 1 | 2 | 0 | 0 | 0 | 6 | 4 |
| ann | 39 | 34 | 5 | 0 | 4 | 0 | 1 | 0 | 0 | 0 | 5 | 8 |
| cd | 39 | 34 | 5 | 0 | 0 | 3 | 2 | 0 | 0 | 0 | 5 | 2 |
| fft | 36 | 31 | 5 | 2 | 0 | 3 | 0 | 0 | 0 | 0 | 5 | 4 |
| functions/biomed_ecg | 26 | 21 | 5 | 0 | 5 | 0 | 0 | 0 | 0 | 0 | 5 | 1 |
| functions/feature_selection | 26 | 21 | 5 | 0 | 2 | 3 | 0 | 0 | 0 | 0 | 5 | 6 |
| functions/graph | 73 | 68 | 5 | 1 | 3 | 1 | 0 | 0 | 2 | 0 | 3 | 22 |
| functions/integrate | 21 | 16 | 5 | 0 | 5 | 0 | 0 | 0 | 0 | 0 | 5 | 6 |
| functions/interpolate_aaa | 24 | 19 | 5 | 0 | 4 | 1 | 0 | 0 | 1 | 0 | 4 | 6 |
| functions/lm_corpus | 12 | 7 | 5 | 0 | 5 | 0 | 0 | 0 | 1 | 0 | 4 | 2 |
| functions/medimage | 23 | 18 | 5 | 3 | 2 | 0 | 0 | 0 | 0 | 0 | 5 | 2 |
| functions/medimg | 67 | 62 | 5 | 0 | 0 | 5 | 0 | 0 | 0 | 1 | 4 | 30 |
| functions/nn_ops | 12 | 7 | 5 | 0 | 4 | 0 | 0 | 1 | 0 | 0 | 5 | 2 |
| functions/pde | 49 | 44 | 5 | 0 | 5 | 0 | 0 | 0 | 0 | 1 | 4 | 7 |
| functions/recipe_run | 7 | 2 | 5 | 4 | 0 | 1 | 0 | 0 | 0 | 0 | 5 | 0 |
| functions/signal_objects | 22 | 17 | 5 | 0 | 4 | 1 | 0 | 0 | 0 | 0 | 5 | 4 |
| functions/single_cell | 21 | 16 | 5 | 4 | 0 | 0 | 1 | 0 | 0 | 0 | 5 | 0 |
| functions/spatial_checks | 14 | 9 | 5 | 2 | 1 | 2 | 0 | 0 | 1 | 0 | 4 | 5 |
| functions/stats_resampling | 29 | 24 | 5 | 0 | 3 | 2 | 0 | 0 | 0 | 0 | 5 | 4 |
| scaler | 27 | 22 | 5 | 0 | 0 | 3 | 2 | 0 | 0 | 0 | 5 | 4 |
| discriminant | 38 | 34 | 4 | 0 | 1 | 1 | 2 | 0 | 0 | 0 | 4 | 2 |
| functions/bayes | 14 | 10 | 4 | 0 | 0 | 0 | 4 | 0 | 0 | 0 | 4 | 4 |
| functions/check_model | 6 | 2 | 4 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 4 | 0 |
| functions/interpolate_tensor | 40 | 36 | 4 | 0 | 0 | 4 | 0 | 0 | 1 | 0 | 3 | 10 |
| functions/linalg_interpolative | 29 | 25 | 4 | 0 | 3 | 1 | 0 | 0 | 0 | 0 | 4 | 9 |
| functions/mcrisk | 150 | 146 | 4 | 0 | 1 | 0 | 3 | 0 | 0 | 1 | 3 | 40 |
| functions/model_selection | 24 | 20 | 4 | 0 | 2 | 1 | 1 | 0 | 2 | 0 | 2 | 5 |
| functions/model_verify | 4 | 0 | 4 | 3 | 0 | 1 | 0 | 0 | 2 | 0 | 2 | 2 |
| functions/optimize_quasi_newton | 30 | 26 | 4 | 0 | 4 | 0 | 0 | 0 | 0 | 0 | 4 | 9 |
| functions/stats_nulls | 65 | 61 | 4 | 0 | 2 | 1 | 1 | 0 | 1 | 0 | 3 | 10 |
| hdbscan | 27 | 23 | 4 | 1 | 3 | 0 | 0 | 0 | 0 | 0 | 4 | 5 |
| linear | 29 | 25 | 4 | 0 | 1 | 2 | 1 | 0 | 0 | 0 | 4 | 4 |
| optimize_objective | 27 | 23 | 4 | 0 | 4 | 0 | 0 | 0 | 0 | 0 | 4 | 1 |
| decomposition | 29 | 26 | 3 | 0 | 0 | 1 | 2 | 0 | 0 | 0 | 3 | 5 |
| density | 34 | 31 | 3 | 0 | 3 | 0 | 0 | 0 | 2 | 0 | 1 | 4 |
| functions/conformance_commands | 9 | 6 | 3 | 2 | 0 | 1 | 0 | 0 | 1 | 0 | 2 | 0 |
| functions/h5ad | 8 | 5 | 3 | 0 | 1 | 1 | 1 | 0 | 2 | 0 | 1 | 3 |
| functions/hierarchy_fn | 21 | 18 | 3 | 0 | 2 | 0 | 1 | 0 | 0 | 1 | 2 | 7 |
| functions/linalg_balance | 5 | 2 | 3 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 3 | 1 |
| functions/lowbit | 16 | 13 | 3 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 5 |
| functions/metrics_pairwise_named | 41 | 38 | 3 | 0 | 1 | 2 | 0 | 0 | 1 | 0 | 2 | 15 |
| functions/ndimage_objects | 8 | 5 | 3 | 0 | 1 | 0 | 2 | 0 | 0 | 0 | 3 | 3 |
| functions/prep | 11 | 8 | 3 | 0 | 1 | 1 | 0 | 1 | 2 | 0 | 1 | 1 |
| functions/sensitivity_sample | 26 | 23 | 3 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 3 | 6 |
| functions/signal_windows | 6 | 3 | 3 | 1 | 0 | 2 | 0 | 0 | 1 | 0 | 2 | 1 |
| functions/sparse_linalg_block | 22 | 19 | 3 | 0 | 3 | 0 | 0 | 0 | 2 | 0 | 1 | 3 |
| functions/utils | 17 | 14 | 3 | 0 | 2 | 0 | 1 | 0 | 0 | 0 | 3 | 7 |
| kernel_approx | 26 | 23 | 3 | 0 | 1 | 0 | 2 | 0 | 0 | 0 | 3 | 4 |
| kernel_ridge | 14 | 11 | 3 | 0 | 2 | 0 | 1 | 0 | 1 | 1 | 1 | 2 |
| mixture | 24 | 21 | 3 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 3 | 2 |
| nn_generator | 26 | 23 | 3 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 3 | 2 |
| signal | 19 | 16 | 3 | 1 | 1 | 1 | 0 | 0 | 1 | 1 | 1 | 4 |
| functions/feature_extraction_image | 16 | 14 | 2 | 2 | 0 | 0 | 0 | 0 | 1 | 0 | 1 | 4 |
| functions/fftpack_convolve | 8 | 6 | 2 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 2 | 2 |
| functions/inspection | 21 | 19 | 2 | 1 | 1 | 0 | 0 | 0 | 1 | 0 | 1 | 2 |
| functions/interpolate_rational | 24 | 22 | 2 | 0 | 1 | 0 | 1 | 0 | 1 | 0 | 1 | 4 |
| functions/io_wavfile | 5 | 3 | 2 | 1 | 0 | 0 | 1 | 0 | 0 | 0 | 2 | 1 |
| functions/isotonic | 7 | 5 | 2 | 0 | 1 | 0 | 1 | 0 | 0 | 0 | 2 | 2 |
| functions/lm_models | 5 | 3 | 2 | 1 | 0 | 0 | 0 | 1 | 0 | 0 | 2 | 2 |
| functions/metrics_reduced | 6 | 4 | 2 | 1 | 1 | 0 | 0 | 0 | 0 | 1 | 1 | 2 |
| functions/ndimage_measure | 39 | 37 | 2 | 0 | 0 | 0 | 1 | 1 | 0 | 0 | 2 | 12 |
| functions/runtime | 17 | 15 | 2 | 0 | 1 | 0 | 1 | 0 | 0 | 0 | 2 | 0 |
| functions/sparse_linalg_operator | 39 | 37 | 2 | 1 | 0 | 0 | 1 | 0 | 0 | 0 | 2 | 18 |
| functions/spatial_geometry | 27 | 25 | 2 | 0 | 2 | 0 | 0 | 0 | 1 | 0 | 1 | 12 |
| functions/spatial_points | 10 | 8 | 2 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 2 | 3 |
| functions/spatial_rectangle | 24 | 22 | 2 | 0 | 2 | 0 | 0 | 0 | 0 | 2 | 0 | 7 |
| functions/stats_continuous | 7869 | 7867 | 2 | 1 | 1 | 0 | 0 | 0 | 0 | 1 | 1 | 1957 |
| functions/stats_fit | 1216 | 1214 | 2 | 0 | 1 | 1 | 0 | 0 | 0 | 0 | 2 | 227 |
| functions/tsa | 11 | 9 | 2 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 2 | 2 |
| functions/utils_extmath | 23 | 21 | 2 | 0 | 1 | 1 | 0 | 0 | 0 | 0 | 2 | 13 |
| functions/utils_sparsefuncs | 27 | 25 | 2 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 2 | 8 |
| scorer | 21 | 19 | 2 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 2 | 0 |
| cnn | 20 | 19 | 1 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 2 |
| dummy | 23 | 22 | 1 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 1 | 4 |
| functions/calibration | 5 | 4 | 1 | 0 | 1 | 0 | 0 | 0 | 1 | 0 | 0 | 2 |
| functions/inspection_grid | 3 | 2 | 1 | 0 | 1 | 0 | 0 | 0 | 0 | 1 | 0 | 1 |
| functions/io_arff | 6 | 5 | 1 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 1 | 0 |
| functions/lm_byte | 1 | 0 | 1 | 0 | 0 | 0 | 0 | 1 | 1 | 0 | 0 | 0 |
| functions/nn_training_top | 23 | 22 | 1 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 1 | 11 |
| functions/resample | 17 | 16 | 1 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 6 |
| functions/sparse_linalg | 9 | 8 | 1 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 2 |
| functions/spatial_plots | 10 | 9 | 1 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 1 | 3 |
| functions/svm | 5 | 4 | 1 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 1 |
| functions/utils_graph | 3 | 2 | 1 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 2 |
| functions/utils_murmurhash | 3 | 2 | 1 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 1 | 0 |
| gp | 44 | 43 | 1 | 0 | 1 | 0 | 0 | 0 | 1 | 0 | 0 | 4 |
| isolation_forest | 17 | 16 | 1 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 1 | 3 |
| cholesky | 4 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| feature_extraction_image | 6 | 6 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| functions/ann | 20 | 20 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 6 |
| functions/base | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| functions/causal | 31 | 31 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 9 |
| functions/compose | 5 | 5 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| functions/config | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 10 |
| functions/conformal | 47 | 47 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 10 |
| functions/constants | 9 | 9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4 |
| functions/cross_vendor | 4 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| functions/ensemble | 5 | 5 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| functions/feature_extraction_text | 3 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| functions/interpolate | 11 | 11 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| functions/linalg_fp64 | 4 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| functions/linalg_fp8 | 59 | 59 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 18 |
| functions/lm_models_tokenizer | 3 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| functions/nn_exporters_onnx | 2 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| functions/nn_import_top | 3 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| functions/nn_importers_onnx | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| functions/nn_training | 41 | 41 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 21 |
| functions/ot | 141 | 141 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 23 |
| functions/ot_bregman | 55 | 55 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 10 |
| functions/ot_gromov | 50 | 50 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 6 |
| functions/ot_lp | 9 | 9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| functions/ot_partial | 22 | 22 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 5 |
| functions/parallel_training | 2 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| functions/pharmacometrics_nmtran | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| functions/random_projection | 2 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| functions/safetensors | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| functions/sensitivity | 10 | 10 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| functions/sparse_entries | 9 | 9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| functions/sparse_linalg_grid | 15 | 15 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 5 |
| functions/sparse_types | 7 | 7 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| functions/special_lse | 9 | 9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| functions/special_roots | 2 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| functions/stats | 124 | 124 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| functions/stats_bernoulli | 15 | 15 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 5 |
| functions/stats_bernoulli_summary | 9 | 9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4 |
| functions/stats_beta | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 8 |
| functions/stats_beta_summary | 53 | 53 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 11 |
| functions/stats_binom | 20 | 20 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 5 |
| functions/stats_binom_summary | 13 | 13 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4 |
| functions/stats_bins | 46 | 46 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 9 |
| functions/stats_chi2 | 32 | 32 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 8 |
| functions/stats_chi2_summary | 42 | 42 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 11 |
| functions/stats_contingency | 24 | 24 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 8 |
| functions/stats_covariance | 14 | 14 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 10 |
| functions/stats_density | 157 | 157 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 23 |
| functions/stats_dirichlet | 11 | 11 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 7 |
| functions/stats_dirichlet_multinomial | 12 | 12 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 5 |
| functions/stats_discrete | 471 | 471 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 126 |
| functions/stats_f | 40 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 8 |
| functions/stats_f_summary | 53 | 53 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 11 |
| functions/stats_gamma | 32 | 32 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 8 |
| functions/stats_gamma_summary | 42 | 42 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 11 |
| functions/stats_geom | 15 | 15 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 5 |
| functions/stats_geom_summary | 9 | 9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4 |
| functions/stats_goodness | 29 | 29 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 5 |
| functions/stats_hypergeom | 25 | 25 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 5 |
| functions/stats_hypergeom_summary | 17 | 17 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4 |
| functions/stats_invwishart | 18 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 7 |
| functions/stats_kde | 66 | 66 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 18 |
| functions/stats_matrix_normal | 15 | 15 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4 |
| functions/stats_matrix_t | 16 | 16 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| functions/stats_mstats | 379 | 379 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 78 |
| functions/stats_multinomial | 16 | 16 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 6 |
| functions/stats_multiple | 17 | 17 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4 |
| functions/stats_multivariate_hypergeom | 16 | 16 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 6 |
| functions/stats_multivariate_normal | 23 | 23 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 5 |
| functions/stats_multivariate_t | 25 | 25 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 5 |
| functions/stats_nbinom | 20 | 20 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 5 |
| functions/stats_nbinom_summary | 13 | 13 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4 |
| functions/stats_norm | 24 | 24 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 8 |
| functions/stats_norm_summary | 31 | 31 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 11 |
| functions/stats_normal_inverse_gamma | 26 | 26 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 5 |
| functions/stats_objects | 177 | 177 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 55 |
| functions/stats_ortho_group | 3 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| functions/stats_pairs | 63 | 63 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 10 |
| functions/stats_poisson | 15 | 15 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 5 |
| functions/stats_poisson_summary | 9 | 9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4 |
| functions/stats_qmc | 14 | 14 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4 |
| functions/stats_randint | 20 | 20 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 5 |
| functions/stats_randint_summary | 13 | 13 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4 |
| functions/stats_random_correlation | 4 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| functions/stats_random_table | 13 | 13 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4 |
| functions/stats_ranks | 27 | 27 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 6 |
| functions/stats_sampling | 135 | 135 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 27 |
| functions/stats_shares | 50 | 50 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 10 |
| functions/stats_special_ortho_group | 3 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| functions/stats_summary | 153 | 153 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 30 |
| functions/stats_t | 32 | 32 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 8 |
| functions/stats_t_summary | 42 | 42 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 11 |
| functions/stats_tests | 89 | 89 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 19 |
| functions/stats_transforms | 77 | 77 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 26 |
| functions/stats_uniform_direction | 3 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| functions/stats_unitary_group | 3 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| functions/stats_vonmises_fisher | 12 | 12 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4 |
| functions/stats_vonmises_fisher_fit | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| functions/stats_wishart | 18 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 7 |
| functions/utils_random | 3 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |

## Uncovered, by family

### (made)

- `AvgPool3d`: stride, padding, ceil_mode, count_include_pad, divisor_override
- `BCELoss`: weight (refused), size_average, reduce
- `BCEWithLogitsLoss`: weight, size_average, reduce
- `BatchNorm3d`: momentum, affine, track_running_stats
- `CELU`: inplace
- `ConvTranspose1d`: padding, output_padding, groups, bias, dilation
- `CrossEntropyLoss`: size_average, ignore_index, reduce, label_smoothing
- `Dropout`: p (default), inplace
- `ELU`: inplace
- `GELU`: approximate
- `GLU`: dim (default)
- `GRU`: num_layers, bias, dropout, bidirectional, output
- `GroupNorm`: affine
- `Hardsigmoid`: inplace
- `Hardswish`: inplace
- `Hardtanh`: inplace
- `HingeEmbeddingLoss`: size_average, reduce
- `HuberLoss`: reduction
- `InstanceNorm1d`: momentum, track_running_stats
- `InstanceNorm2d`: momentum, track_running_stats
- `InstanceNorm3d`: momentum, track_running_stats
- `KLDivLoss`: size_average, reduce, log_target
- `L1Loss`: size_average, reduce
- `LSTM`: num_layers, bias, dropout, bidirectional, proj_size, output
- `LazyConv1d`: stride, padding, groups, bias, padding_mode
- `LazyConv2d`: dilation, groups, padding_mode
- `LazyConv3d`: stride, padding, dilation, groups, bias
- `LazyConvTranspose1d`: stride, padding, output_padding, groups, bias, dilation
- `LazyConvTranspose2d`: stride, padding, output_padding, groups, bias, dilation
- `LazyConvTranspose3d`: stride, padding, output_padding, groups, bias, dilation
- `LazyLinear`: bias
- `LeakyReLU`: inplace
- `LogSoftmax`: dim (default)
- `MSELoss`: reduce
- `MaxPool3d`: stride, padding, dilation, ceil_mode
- `Mish`: inplace
- `MultiLabelSoftMarginLoss`: weight, size_average, reduce
- `MultiMarginLoss`: weight, size_average, reduce
- `MultiheadAttention`: dropout, add_bias_kv, add_zero_attn, kdim, vdim, source, is_causal, attn_mask, key_padding_mask
- `NLLLoss`: weight, size_average, reduce
- `PReLU`: init
- `PoissonNLLLoss`: size_average, eps, reduce
- `RNN`: num_layers, nonlinearity, bias, dropout, bidirectional, output
- `ReLU`: inplace
- `ReLU6`: inplace
- `SELU`: inplace
- `SiLU`: inplace
- `SmoothL1Loss`: size_average, reduce
- `SoftMarginLoss`: size_average, reduce
- `Softmin`: dim (default)
- `Sparsemax`: k
- `Threshold`: inplace
- `TokenCrossEntropyLoss`: ignore_index, reduction
- `TransformerDecoderLayer`: activation, bias, tgt_is_causal, tgt_key_padding_mask, memory_key_padding_mask
- `TransformerEncoderLayer`: activation, norm_first, bias, is_causal, key_padding_mask

### ann

- `CagraIndex`: search_width, max_iterations, random_state
- `IVFRaBitQIndex.search`: filter
- `IVFSQIndex`: max_train_points_per_cluster

### bayes

- `HMC`: step_size (default), target_accept_prob
- `LinearRegressionModel`: fit_intercept, prior_scale, intercept_scale
- `LogisticRegressionModel`: prior_scale, intercept_scale
- `MCMC`: progress_bar, jit_model_args
- `MCMC.get_extra_fields`: group_by_chain
- `MCMC.summary`: var_names
- `UserModel`: param_names

### biomed

- `ComBat`: categorical_cols, parametric, mean_only, ref_batch
- `CoxTimeVaryingFitter`: alpha, l1_ratio, strata
- `CoxTimeVaryingFitter.fit`: weights_col, strata, step_size, precision, r_precision, max_steps

### causal

- `DRLearner`: min_propensity, mc_agg
- `DRLearner.ate`: T0, T1
- `DRLearner.effect_interval`: alpha
- `IPWEstimator`: alpha
- `NearestNeighborMatch`: n_jobs
- `SLearner`: allow_missing (refused)
- `SLearner.ate`: T0, T1
- `SLearner.ate_interval`: T0, T1, alpha
- `SLearner.effect_interval`: T0, T1, alpha
- `TLearner`: allow_missing
- `TLearner.ate`: T0, T1
- `TLearner.ate_interval`: T0, T1
- `TLearner.effect_interval`: T0, T1
- `XLearner`: allow_missing
- `XLearner.ate`: T0, T1
- `XLearner.ate_interval`: T0, T1, alpha
- `XLearner.effect_interval`: alpha

### cd

- `ElasticNet`: copy_X, devices
- `ElasticNet.fit`: check_input
- `ElasticNet.score`: sample_weight
- `Lasso.fit`: check_input

### cluster_ext

- `BallTree.kernel_density`: atol, rtol, breadth_first, return_log
- `BallTree.query`: return_distance, dualtree, breadth_first, sort_results
- `BallTree.query_radius`: count_only
- `BallTree.two_point_correlation`: dualtree
- `KDTree`: metric_params
- `KDTree.kernel_density`: atol, rtol, breadth_first
- `KDTree.two_point_correlation`: dualtree
- `NeighborhoodComponentsAnalysis`: verbose
- `NeighborhoodComponentsAnalysis.get_feature_names_out`: input_features
- `SpectralBiclustering`: svd_method, n_svd_vecs, mini_batch, init (refused), random_state
- `SpectralCoclustering`: random_state

### cnn

- `CNNClassifier`: eps

### compose

- `ColumnTransformer`: n_jobs, transformer_weights, verbose, verbose_feature_names_out
- `ColumnTransformer.fit`: y
- `ColumnTransformer.fit_transform`: y
- `ColumnTransformer.get_feature_names_out`: input_features
- `FeatureUnion`: n_jobs, verbose
- `FeatureUnion.get_feature_names_out`: input_features
- `TransformedTargetRegressor`: check_inverse
- `TransformedTargetRegressor.score`: sample_weight
- `make_column_transformer`: sparse_threshold, n_jobs, verbose, verbose_feature_names_out

### conformal

- `ConformalizedQuantileRegressor`: estimator, prefit
- `ConformalizedQuantileRegressor.conformalize`: predict_params, predict_params_arrays
- `ConformalizedQuantileRegressor.fit`: fit_params, fit_params_arrays
- `ConformalizedQuantileRegressor.predict_interval`: minimize_interval_width, allow_infinite_bounds, symmetric_correction
- `CrossConformalRegressor`: conformity_score, n_jobs, verbose
- `CrossConformalRegressor.fit_conformalize`: fit_params, predict_params, params_arrays
- `CrossConformalRegressor.predict_interval`: aggregate_predictions (default), minimize_interval_width, allow_infinite_bounds
- `SplitConformalClassifier`: n_jobs, verbose, k_reg, lambda_reg
- `SplitConformalClassifier.conformalize`: predict_params, predict_params_arrays
- `SplitConformalClassifier.fit`: fit_params, fit_params_arrays
- `SplitConformalClassifier.predict_set`: conformity_score_params
- `SplitConformalRegressor`: conformity_score, n_jobs, verbose
- `SplitConformalRegressor.conformalize`: predict_params, predict_params_arrays
- `SplitConformalRegressor.fit`: fit_params, fit_params_arrays
- `SplitConformalRegressor.predict_interval`: minimize_interval_width, allow_infinite_bounds (refused)

### copula

- `ClaytonCopula.cdf`: args
- `ClaytonCopula.logpdf`: args (refused)
- `ClaytonCopula.pdf`: args
- `ClaytonCopula.rvs`: args
- `FrankCopula`: k_dim
- `FrankCopula.cdf`: args
- `FrankCopula.logpdf`: args
- `FrankCopula.pdf`: args
- `FrankCopula.rvs`: args
- `GaussianCopula`: k_dim (refused)
- `GaussianCopula.pdf`: args
- `GaussianCopula.rvs`: args
- `GumbelCopula`: k_dim
- `GumbelCopula.cdf`: args
- `GumbelCopula.logpdf`: args
- `GumbelCopula.pdf`: args
- `GumbelCopula.rvs`: args
- `StudentTCopula.logpdf`: args
- `StudentTCopula.pdf`: args
- `StudentTCopula.rvs`: args

### covariance

- `EmpiricalCovariance`: store_precision
- `EmpiricalCovariance.error_norm`: norm, scaling, squared
- `GraphicalLasso`: tol, verbose, assume_centered
- `GraphicalLasso.error_norm`: norm, scaling, squared
- `GraphicalLassoCV`: enet_tol, n_jobs, verbose, eps
- `GraphicalLassoCV.error_norm`: norm, scaling, squared
- `LedoitWolf`: store_precision, assume_centered
- `LedoitWolf.error_norm`: norm, scaling, squared
- `OAS`: assume_centered
- `OAS.error_norm`: norm, scaling, squared
- `ShrunkCovariance`: store_precision, assume_centered
- `ShrunkCovariance.error_norm`: norm, scaling, squared

### cross_vendor

- `Coordinator`: max_gradient_bytes, chained, log_path
- `Worker`: state, device, chained, lr_for_step, log_path, checkpoint_dir, checkpoint_steps, expected_commits, retain_gradients

### csp

- `CSP`: norm_trace, cov_method_params
- `SPoC`: reg, log, cov_method_params, rank

### dart

- `DARTClassifier`: reg_lambda, max_bin, max_drop, drop_seed (refused), max_delta_step, colsample_bytree, subsample, subsample_freq, feature_fraction_seed, bagging_seed
- `DARTClassifier.score`: sample_weight
- `DARTRegressor`: max_bin, max_drop, xgboost_dart_mode, uniform_drop, feature_fraction_seed, bagging_seed
- `DARTRegressor.score`: sample_weight

### decomposition

- `PCA`: copy
- `PCA.get_feature_names_out`: input_features
- `TruncatedSVD.get_feature_names_out`: input_features

### density

- `DBSCAN`: n_jobs, max_mbytes_per_batch (refused), max_iterations (refused)

### discriminant

- `LinearDiscriminantAnalysis.get_feature_names_out`: input_features
- `QuadraticDiscriminantAnalysis`: priors, store_covariance, tol

### dummy

- `DummyClassifier.score`: sample_weight

### ensemble_boost

- `AdaBoostClassifier.score`: sample_weight
- `AdaBoostClassifier.staged_score`: sample_weight
- `AdaBoostRegressor`: learning_rate
- `AdaBoostRegressor.score`: sample_weight
- `AdaBoostRegressor.staged_score`: sample_weight
- `BaggingClassifier`: warm_start, n_jobs (refused), verbose
- `BaggingClassifier.score`: sample_weight
- `BaggingRegressor`: max_features (default), oob_score, n_jobs, verbose
- `BaggingRegressor.score`: sample_weight

### ensemble_search

- `GridSearchCV`: verbose, pre_dispatch, return_train_score
- `GridSearchCV.fit`: groups
- `HalvingGridSearchCV`: resource, max_resources, aggressive_elimination, scoring, refit, error_score, return_train_score, random_state, n_jobs, verbose
- `HalvingGridSearchCV.fit`: groups, sample_weight
- `HalvingRandomSearchCV`: resource, max_resources, aggressive_elimination, scoring, refit, error_score, return_train_score, n_jobs, verbose
- `HalvingRandomSearchCV.fit`: groups, sample_weight
- `RandomizedSearchCV`: scoring, n_jobs, refit, verbose, pre_dispatch, return_train_score
- `RandomizedSearchCV.fit`: groups, sample_weight

### ensemble_select

- `IterativeImputer`: tol, fill_value, skip_complete, verbose
- `IterativeImputer.fit_transform`: y
- `IterativeImputer.get_feature_names_out`: input_features
- `RFE`: step (refused), verbose
- `RFE.fit`: feature_importances
- `RFE.fit_transform`: feature_importances, sample_weight
- `RFE.get_feature_names_out`: input_features
- `RFECV`: step, min_features_to_select, verbose, n_jobs
- `RFECV.fit`: feature_importances
- `RFECV.fit_transform`: feature_importances, sample_weight
- `RFECV.get_feature_names_out`: input_features
- `SelectFromModel`: norm_order, max_features
- `SelectFromModel.fit`: feature_importances, sample_weight
- `SelectFromModel.fit_transform`: feature_importances, sample_weight
- `SelectFromModel.get_feature_names_out`: input_features
- `SelectFromModel.partial_fit`: classes, sample_weight
- `SequentialFeatureSelector`: tol, direction, scoring, n_jobs
- `SequentialFeatureSelector.get_feature_names_out`: input_features

### ensemble_vote

- `CalibratedClassifierCV.score`: sample_weight
- `MultiOutputClassifier`: n_jobs
- `MultiOutputClassifier.fit`: sample_weight
- `MultiOutputClassifier.partial_fit`: sample_weight
- `MultiOutputRegressor`: n_jobs
- `MultiOutputRegressor.partial_fit`: sample_weight
- `MultiOutputRegressor.score`: sample_weight
- `OneVsRestClassifier`: n_jobs, verbose
- `OneVsRestClassifier.score`: sample_weight
- `StackingClassifier`: n_jobs, verbose
- `StackingClassifier.fit_transform`: sample_weight
- `StackingClassifier.get_feature_names_out`: input_features
- `StackingClassifier.score`: sample_weight
- `StackingRegressor`: n_jobs, verbose
- `StackingRegressor.fit`: sample_weight
- `StackingRegressor.fit_transform`: sample_weight
- `StackingRegressor.get_feature_names_out`: input_features
- `StackingRegressor.score`: sample_weight
- `VotingClassifier`: n_jobs (refused)
- `VotingClassifier.fit`: sample_weight
- `VotingClassifier.fit_transform`: sample_weight
- `VotingClassifier.get_feature_names_out`: input_features
- `VotingClassifier.score`: sample_weight
- `VotingRegressor`: n_jobs, verbose
- `VotingRegressor.fit_transform`: sample_weight
- `VotingRegressor.get_feature_names_out`: input_features
- `VotingRegressor.score`: sample_weight

### explain

- `ImportedTreeModel.predict`: raw_score, start_iteration, num_iteration, pred_contrib, validate_features
- `TreeExplainer`: feature_names, approximate, link, linearize_link
- `TreeExplainer.shap_interaction_values`: tree_limit, y
- `TreeExplainer.shap_values`: check_additivity

### extra_trees

- `ExtraTreesClassifier`: min_samples_split, min_samples_leaf, min_weight_fraction_leaf, min_impurity_decrease, verbose, max_samples
- `ExtraTreesClassifier.from_arrays`: inference_engine, missing_go_to_left, n_node_samples
- `ExtraTreesRegressor`: min_samples_split, min_samples_leaf, min_weight_fraction_leaf, min_impurity_decrease, trees_per_shard
- `ExtraTreesRegressor.from_arrays`: inference_engine, missing_go_to_left, n_node_samples
- `ExtraTreesRegressor.score`: sample_weight

### feature_extraction_text

- `CountVectorizer`: input (refused), encoding, decode_error, strip_accents, lowercase, stop_words, max_df, min_df, max_features, vocabulary
- `CountVectorizer.get_feature_names_out`: input_features
- `DictVectorizer`: dtype, separator, sparse, sort
- `DictVectorizer.get_feature_names_out`: input_features
- `DictVectorizer.restrict`: indices
- `FeatureHasher`: dtype
- `FeatureHasher.fit`: X, y
- `HashingVectorizer`: input (refused), encoding, decode_error, strip_accents, lowercase, stop_words, token_pattern, ngram_range, analyzer, binary, dtype
- `TfidfTransformer`: sublinear_tf
- `TfidfTransformer.get_feature_names_out`: input_features
- `TfidfTransformer.transform`: copy
- `TfidfVectorizer`: input (refused), encoding, decode_error, strip_accents, lowercase, analyzer, stop_words, token_pattern, ngram_range, max_df, min_df, max_features, vocabulary, binary, dtype, smooth_idf, sublinear_tf
- `TfidfVectorizer.get_feature_names_out`: input_features

### fft

- `InverseRealSHT`: csphase
- `InverseRealVectorSHT`: norm, csphase
- `RealVectorSHT`: norm, csphase

### forecast

- `ARIMA`: verbose
- `ARIMA.forecast`: level
- `ARIMA.forecast_interval`: exog
- `ARIMA.predict`: level, exog
- `ARIMA.predict_interval`: level (default)

### forecast_seq

- `AutoTheta.forecast`: level, fitted
- `AutoTheta.forecast_interval`: level (refused)
- `AutoTheta.predict`: level
- `DynamicOptimizedTheta`: model
- `DynamicOptimizedTheta.forecast`: level, fitted
- `DynamicOptimizedTheta.forecast_interval`: fitted
- `DynamicOptimizedTheta.predict`: level
- `DynamicTheta`: model
- `DynamicTheta.forecast`: level, fitted
- `DynamicTheta.predict`: level
- `ETS`: gamma
- `ETS.forecast`: level, fitted
- `ETS.forecast_interval`: n_paths
- `ETS.predict`: level
- `OptimizedTheta`: model
- `OptimizedTheta.forecast`: level, fitted
- `OptimizedTheta.forecast_interval`: fitted
- `OptimizedTheta.predict`: level
- `Theta`: model
- `Theta.forecast`: level, fitted
- `Theta.forecast_interval`: fitted
- `Theta.predict`: level

### forecast_x

- `AutoARIMA.fit`: h, maxiter, truncate
- `AutoARIMA.forecast`: level
- `AutoARIMA.predict`: level
- `AutoARIMA.predict_interval`: level (default)
- `AutoARIMA.search`: h, maxiter
- `CrostonClassic.forecast`: level, fitted (refused)
- `CrostonClassic.forecast_interval`: level
- `CrostonClassic.predict`: level (refused)
- `CrostonOptimized`: alias
- `CrostonOptimized.forecast`: level, fitted
- `CrostonOptimized.forecast_interval`: fitted
- `CrostonOptimized.predict`: level
- `CrostonSBA`: alias
- `CrostonSBA.forecast`: level, fitted
- `CrostonSBA.forecast_interval`: fitted
- `CrostonSBA.predict`: level
- `ExponentialSmoothing`: start_periods (default), eps
- `ExponentialSmoothing.forecast`: index (refused)
- `ExponentialSmoothing.get_level`: index
- `ExponentialSmoothing.get_season`: index
- `ExponentialSmoothing.get_trend`: index
- `ExponentialSmoothing.score`: index
- `GARCH`: p (refused), hold_back
- `GARCH.forecast`: seed
- `GARCH.simulate`: x
- `ProphetForecaster`: changepoints, changepoint_range, seasonality_prior_scale, holidays_prior_scale, changepoint_prior_scale
- `ProphetForecaster.add_seasonality`: prior_scale
- `ProphetForecaster.features`: holidays
- `ProphetForecaster.fit`: holidays
- `ProphetForecaster.objective_gradient`: holidays, cap, floor
- `ProphetForecaster.predict`: holidays
- `STL`: seasonal, trend, low_pass, trend_deg, low_pass_deg
- `VAR.fit`: verbose

### forest

- `RandomForestClassifier`: min_samples_split, min_samples_leaf, min_weight_fraction_leaf, min_impurity_decrease, n_jobs, verbose, ccp_alpha, max_samples (refused), monotonic_cst, n_bins, n_streams, max_batch_size
- `RandomForestClassifier.from_arrays`: inference_engine, missing_go_to_left, n_node_samples
- `RandomForestRegressor`: min_samples_split, min_samples_leaf, min_weight_fraction_leaf, min_impurity_decrease, n_bins, n_streams, max_batch_size, trees_per_shard
- `RandomForestRegressor.from_arrays`: inference_engine

### functions/array_stats

- `median`: overwrite_input, out
- `nanmedian`: overwrite_input, keepdims, out
- `nanpercentile`: overwrite_input, keepdims, out, weights
- `nanquantile`: overwrite_input, keepdims, out
- `percentile`: overwrite_input, keepdims, out, weights
- `quantile`: overwrite_input

### functions/astro

- `astro.ballistic_trajectory`: t0, atol, max_step, first_step, max_steps
- `astro.ecef2enu`: ell
- `astro.ecef2ned`: ell
- `astro.enu2geodetic`: ell
- `astro.euler_to_quaternion`: scalar_first
- `astro.geodetic2ned`: ell
- `astro.kepler_propagate`: newton_iterations (refused)
- `astro.ned2ecef`: ell
- `astro.ned2geodetic`: ell
- `astro.propagate_orbits`: t0 (refused), atol, max_step, first_step, max_steps
- `astro.quaternion_rotate`: scalar_first
- `astro.quaternion_slerp`: scalar_first
- `astro.quaternion_to_euler`: scalar_first
- `astro.quaternion_to_matrix`: scalar_first
- `astro.state_to_kepler`: deg
- `astro.vincenty_direct`: tol (refused), max_iter
- `astro.vincenty_inverse`: tol, max_iter (refused)

### functions/bayes

- `bayes.ess`: var_names
- `bayes.mcse`: var_names
- `bayes.rhat`: var_names
- `bayes.summary`: var_names

### functions/bayesopt

- `bayesopt.bayes_opt`: q, maximize, beta, seed, outcome_constraints
- `bayesopt.make_optimizer`: maximize, beta
- `bayesopt.optimize_acqf`: retry_on_optimization_warning
- `bayesopt.optimize_acqf_discrete`: unique
- `bayesopt.q_noisy_expected_improvement`: cache_root, fat
- `bayesopt.single_task_gp`: outputscale, maxiter
- `bayesopt.single_task_gp_vjp`: prior, outputscale, train_Yvar, bounds

### functions/biomed_ecg

- `ecg.calc_mean_hr`: fs, min_rr
- `ecg.pan_tompkins_detect`: lowcut, highcut, order

### functions/biomed_survival

- `survival.add_covariate_to_timeline`: add_enum, cumulative_sum (default), cumulative_sum_prefix, delay
- `survival.concordance_index_time_varying`: strata
- `survival.proportional_hazard_test`: ties, weights, strata
- `survival.schoenfeld_residuals`: ties, weights, strata
- `survival.survival_along_path`: strata

### functions/biomed_survival_path

- `survival.cox_elastic_net_path`: n_alphas, alpha_min_ratio, max_iter, ties, weights, strata, entry

### functions/calibration

- `calibration.calibration_curve`: pos_label (refused)

### functions/catalog

- `catalog.portability`: to_language, from_device, to_device, from_vendor, to_vendor, supported
- `catalog.search`: domain (refused), composable

### functions/cde

- `cde.cdeint`: atol, first_step, grid_points
- `cde.cdeint_vjp`: atol, step_size, first_step, grid_points
- `cde.cubic_path`: t
- `cde.hermite_cubic_coefficients_with_backward_differences`: t
- `cde.interpolation_coeffs_vjp`: rectilinear
- `cde.logsig_windows`: t
- `cde.logsig_windows_vjp`: t
- `cde.natural_cubic_coeffs`: t
- `cde.neural_cde_fit`: step_size, weight_decay, t
- `cde.neural_cde_fit_vjp`: step_size, t
- `cde.neural_cde_predict`: step_size, t
- `cde.neural_cde_predict_vjp`: step_size, with_grad_path, t
- `cde.path_evaluate`: grid_points
- `cde.path_evaluate_vjp`: grid_points

### functions/check

- `check`: fit_both, max_rows, library, result_class, fit
- `recipe`: fit_params, method, score, digest, parameters, path, X, y, X_test

### functions/check_model

- `verification.check_model`: inputs, method, estimator, library

### functions/chem

- `chem.maxmin_pick`: seed
- `chem.molecular_descriptors`: atom_ptr, atomic_num, formal_charge, is_aromatic, num_hs, isotope, bond_ptr, bond_begin, bond_end, bond_type, chirality
- `chem.morgan_fingerprint`: chirality
- `chem.path_fingerprint`: branched_paths (refused), atom_ptr, atomic_num, formal_charge, is_aromatic, num_hs, isotope, bond_ptr, bond_begin, bond_end, bond_type, chirality

### functions/cluster

- `cluster.affinity_propagation`: convergence_iter, max_iter, damping, copy, verbose, return_n_iter
- `cluster.cluster_optics_xi`: min_cluster_size (refused), xi (default), predecessor_correction
- `cluster.compute_optics_graph`: n_jobs (default)
- `cluster.dbscan`: p, n_jobs, sample_weight
- `cluster.estimate_bandwidth`: random_state (default), n_jobs
- `cluster.get_bin_seeds`: min_bin_freq
- `cluster.k_means`: max_iter, verbose, tol, copy_x, return_n_iter
- `cluster.kmeans_plusplus`: x_squared_norms
- `cluster.linkage_tree`: n_clusters, affinity
- `cluster.mean_shift`: bin_seeding, min_bin_freq, cluster_all, n_jobs, seeds
- `cluster.spectral_clustering`: n_components, n_init, eigen_tol, verbose

### functions/cluster_vq

- `cluster.vq.kmeans`: thresh, check_finite, rng
- `cluster.vq.kmeans2`: thresh, check_finite, rng
- `cluster.vq.vq`: check_finite
- `cluster.vq.whiten`: check_finite

### functions/conformance_commands

- `conformance_export`: out (refused), from_card, force

### functions/control

- `control.dlqe`: NN
- `control.dlqr`: N
- `control.feedback`: sign (refused)
- `control.linear_mpc`: max_iter, u_upper, x_lower, x_ref, u_ref
- `control.linear_mpc_simulate`: max_iter, eps, P, u_upper, x_lower, x_upper, u_ref
- `control.lqe`: NN
- `control.minreal`: tol

### functions/control_trajectory

- `control.ilqr`: lqr_iter, max_linesearch_iter, eps, linesearch_decay, u_upper
- `control.ilqr_vjp`: lqr_iter, max_linesearch_iter, eps, linesearch_decay
- `control.mpc_simulate`: final_cost, lqr_iter, max_linesearch_iter, eps, linesearch_decay, full_output, u_upper
- `control.mpc_simulate_vjp`: final_cost, lqr_iter, max_linesearch_iter, eps, linesearch_decay, u_lower, u_upper
- `control.mpc_step`: lqr_iter, max_linesearch_iter, eps, linesearch_decay, u_lower, u_upper

### functions/covariance

- `covariance.empirical_covariance`: assume_centered
- `covariance.graphical_lasso`: tol (refused), enet_tol, verbose, eps
- `covariance.ledoit_wolf`: assume_centered, block_size (refused)
- `covariance.ledoit_wolf_shrinkage`: block_size
- `covariance.oas`: assume_centered

### functions/csgraph

- `sparse.csgraph.connected_components`: return_labels
- `sparse.csgraph.dijkstra`: unweighted, limit
- `sparse.csgraph.laplacian`: copy, dtype
- `sparse.csgraph.minimum_spanning_tree`: overwrite
- `sparse.csgraph.shortest_path`: overwrite

### functions/csgraph_forms

- `sparse.csgraph.breadth_first_tree`: directed
- `sparse.csgraph.csgraph_from_dense`: nan_null, infinity_null
- `sparse.csgraph.csgraph_masked_from_dense`: nan_null, copy
- `sparse.csgraph.depth_first_tree`: directed

### functions/csgraph_more

- `sparse.csgraph.breadth_first_order`: return_predecessors
- `sparse.csgraph.depth_first_order`: directed, return_predecessors
- `sparse.csgraph.floyd_warshall`: unweighted, overwrite
- `sparse.csgraph.johnson`: directed, unweighted

### functions/cvxlayers

- `cvxlayers.cone_program`: eps, max_iter, P
- `cvxlayers.cone_program_vjp`: z, l, q
- `cvxlayers.constrained_least_squares`: eps, max_iter, A, b
- `cvxlayers.linear_program`: eps, max_iter, A, b
- `cvxlayers.project_polytope`: eps, max_iter
- `cvxlayers.quadratic_program`: eps, max_iter

### functions/dae

- `dae.consistent_initial_conditions`: t0, rtol, atol
- `dae.consistent_initial_conditions_vjp`: t0, rtol, atol
- `dae.solve_dae`: direction
- `dae.solve_dae_vjp`: max_step, yp0

### functions/datasets

- `datasets.make_biclusters`: noise, shuffle, random_state
- `datasets.make_checkerboard`: noise, shuffle
- `datasets.make_classification`: n_informative, n_classes (refused), class_sep
- `datasets.make_friedman1`: noise, random_state
- `datasets.make_friedman2`: noise, random_state
- `datasets.make_friedman3`: noise
- `datasets.make_gaussian_quantiles`: random_state
- `datasets.make_low_rank_matrix`: effective_rank, tail_strength, random_state
- `datasets.make_moons`: noise, random_state
- `datasets.make_regression`: tail_strength, shuffle
- `datasets.make_s_curve`: noise
- `datasets.make_sparse_spd_matrix`: random_state
- `datasets.make_sparse_uncorrelated`: random_state
- `datasets.make_swiss_roll`: random_state

### functions/datasets_svmlight

- `datasets.dump_svmlight_file`: zero_based, comment, multilabel, query_id
- `datasets.load_svmlight_file`: n_features, dtype, multilabel, zero_based, offset, length
- `datasets.load_svmlight_files`: n_features, dtype, zero_based, offset, length

### functions/dde

- `dde.solve_dde`: atol (default), direction
- `dde.solve_dde_vjp`: events, first_step, rtol, atol, terminal, direction

### functions/decomposition_module

- `decomposition.dict_learning`: tol, n_jobs, verbose, return_n_iter, positive_dict, positive_code, method_max_iter
- `decomposition.dict_learning_online`: return_code, verbose, n_jobs, positive_dict, positive_code, method_max_iter, tol, max_no_improvement
- `decomposition.fastica`: compute_sources, return_n_iter
- `decomposition.non_negative_factorization`: alpha_W, verbose, shuffle
- `decomposition.randomized_svd`: flip_sign
- `decomposition.sparse_encode`: copy_cov, n_jobs, check_input, verbose, init

### functions/differentiate

- `differentiate.check_gradient`: rtol, tolerances, maxiter, step_factor, args, step_direction
- `differentiate.derivative`: step_factor (refused)
- `differentiate.difference_vjp`: tolerances, maxiter (refused), step_factor, initial_step
- `differentiate.hessian`: tolerances, step_factor
- `differentiate.jacobian`: tolerances, maxiter, step_factor, initial_step, step_direction

### functions/dmd

- `dmd.bopdmd_fit`: init_lambda, maxiter, tol, eps_stall (refused)
- `dmd.cdmd_fit`: tlsq_rank, opt, forward_backward, tikhonov_regularization
- `dmd.dmd_dynamics`: t0, dt
- `dmd.dmdc_fit`: tlsq_rank, opt, svd_rank_omega
- `dmd.fbdmd_fit`: tlsq_rank, exact, opt, tikhonov_regularization
- `dmd.hankeldmd_fit`: tlsq_rank, exact, opt, forward_backward, tikhonov_regularization
- `dmd.hodmd_fit`: tlsq_rank, exact, opt, forward_backward
- `dmd.mrdmd_fit`: tlsq_rank, max_cycles
- `dmd.optdmd_fit`: tlsq_rank, opt
- `dmd.rdmd_fit`: seed, tlsq_rank, opt, forward_backward, tikhonov_regularization, exact
- `dmd.spdmd_fit`: tlsq_rank, forward_backward, abs_tolerance (refused), rel_tolerance, max_iterations, rho, verbose, release_memory, Y

### functions/feature_extraction_image

- `feature_extraction.image.grid_to_graph`: dtype
- `feature_extraction.image.img_to_graph`: dtype (refused)

### functions/feature_selection

- `feature_selection.mutual_info_classif`: copy, n_jobs
- `feature_selection.mutual_info_regression`: copy, n_jobs
- `feature_selection.r_regression`: force_finite

### functions/fem

- `fem.assemble_matrix`: cell_type, block_size, coefficient_on, quadrature_degree, dofmap
- `fem.assemble_operator`: cell_type, degree, block_size, coefficient_on, program, tag, quadrature_degree, dofmap, lmbda, args, facet_tags
- `fem.assemble_vector`: cell_type, block_size, coefficient_on, program, tag (refused), quadrature_degree, dofmap, args, facet_tags (refused)
- `fem.assemble_vjp`: cell_type, degree, block_size, coefficient_on, program, tag, quadrature_degree, dofmap, args, facet_tags
- `fem.create_mesh`: cell_type
- `fem.function_space`: cell_type
- `fem.locate_dofs`: cell_type, dofmap
- `fem.quadrature`: degree (default)
- `fem.refine`: cell_type

### functions/fft

- `fft.fft2`: s, norm, overwrite_x, workers, pairs, out
- `fft.fftn`: overwrite_x, workers, pairs, out
- `fft.hfft`: n, axis, norm, overwrite_x, workers, out
- `fft.ifft`: n, axis, norm, overwrite_x, workers, out
- `fft.ifft2`: s, axes, norm, overwrite_x, workers, pairs, out
- `fft.ifftn`: s, norm, overwrite_x, workers, pairs, out
- `fft.ihfft`: n, axis, norm, overwrite_x, workers, pairs, out
- `fft.irfft`: overwrite_x, workers, out (refused)
- `fft.irfft2`: axes (refused), norm, overwrite_x, workers, pairs, out
- `fft.irfftn`: axes, norm, overwrite_x, workers, pairs, out
- `fft.rfft`: overwrite_x (default), workers (default), pairs, out (refused)
- `fft.rfft2`: s, axes, norm, overwrite_x, workers, pairs, out
- `fft.rfftn`: axes (refused), norm, overwrite_x, workers, pairs, out

### functions/fft_hermitian

- `fft.hfft2`: s, axes, norm, overwrite_x, workers, pairs, out
- `fft.hfftn`: s, axes, norm, overwrite_x, workers, pairs, out
- `fft.ihfft2`: s, axes, norm, overwrite_x, workers, pairs, out
- `fft.ihfftn`: s, axes, norm, overwrite_x, workers, pairs, out

### functions/fft_real

- `fft.dct`: overwrite_x, workers, orthogonalize
- `fft.dctn`: axes (refused), norm, overwrite_x, workers, orthogonalize
- `fft.dst`: n, axis, norm, overwrite_x, workers, orthogonalize
- `fft.dstn`: s, axes, norm, overwrite_x, workers, orthogonalize
- `fft.idct`: n, axis, overwrite_x, workers, orthogonalize
- `fft.idctn`: s, axes, norm, overwrite_x, workers, orthogonalize
- `fft.idst`: n, axis, norm, overwrite_x, workers, orthogonalize
- `fft.idstn`: s, axes, norm, overwrite_x, workers, orthogonalize
- `fft.ifht`: bias

### functions/fftpack

- `fftpack.cc_diff`: period
- `fftpack.irfft`: axis, overwrite_x
- `fftpack.itilbert`: period
- `fftpack.rfft`: overwrite_x
- `fftpack.sc_diff`: period
- `fftpack.ss_diff`: period
- `fftpack.tilbert`: period

### functions/fftpack_convolve

- `fftpack.convolve.convolve`: overwrite_x
- `fftpack.convolve.convolve_z`: overwrite_x

### functions/fftpack_real

- `fftpack.dct`: n, axis, norm, overwrite_x
- `fftpack.dctn`: shape, axes, norm, overwrite_x
- `fftpack.dst`: type, n, axis, norm, overwrite_x
- `fftpack.dstn`: shape, axes, norm, overwrite_x
- `fftpack.idct`: n, axis, norm, overwrite_x
- `fftpack.idctn`: shape, axes, norm, overwrite_x
- `fftpack.idst`: n, axis, norm, overwrite_x
- `fftpack.idstn`: shape, axes, norm, overwrite_x

### functions/fftpack_transforms

- `fftpack.fft`: n, axis, overwrite_x
- `fftpack.fft2`: shape, axes, overwrite_x
- `fftpack.fftn`: overwrite_x
- `fftpack.fftshift`: axes
- `fftpack.ifft`: n, axis, overwrite_x
- `fftpack.ifft2`: shape, axes, overwrite_x
- `fftpack.ifftn`: shape, axes, overwrite_x
- `fftpack.ifftshift`: axes

### functions/geostat

- `standard_bins`: dim, latlon, mesh_type, field_shape
- `vario_estimate`: sampling_size (refused), sampling_seed, latlon, no_data, mask, mesh_type, mean, normalizer, trend, fit_normalizer

### functions/graph

- `co_occurrence`: n_splits (refused), n_jobs, backend, show_progress_bar
- `nhood_enrichment`: min_cell_count (refused)

### functions/h5ad

- `adapters.h5ad.write_h5ad`: compression_opts (refused), as_dense (refused), convert_strings_to_categoricals

### functions/hierarchy_fn

- `cluster.hierarchy.fcluster`: depth, R
- `cluster.hierarchy.inconsistent`: d (default)

### functions/hierarchy_trees

- `cluster.hierarchy.dendrogram`: get_leaves, show_leaf_counts, above_threshold_color, link_color_palette
- `cluster.hierarchy.fclusterdata`: depth, R (refused)
- `cluster.hierarchy.is_valid_im`: warning, throw (refused), name (refused)
- `cluster.hierarchy.is_valid_linkage`: throw (refused)

### functions/image

- `image.resample_to_spacing`: is_seg (refused), force_separate_z, separate_z_anisotropy_threshold
- `image.rescale`: cval, clip, preserve_range, anti_aliasing_sigma, channel_axis
- `image.resize`: cval, clip, box (refused)

### functions/infer

- `infer.auto_laplace_approximation`: init_loc
- `infer.auto_low_rank_multivariate_normal`: init_scale, init_loc
- `infer.auto_multivariate_normal`: init_scale, init_loc
- `infer.auto_normal`: init_scale, init_loc
- `infer.elbo_loss`: alpha
- `infer.elbo_value_and_grad`: alpha
- `infer.guide_vjp`: rng_key, num_samples
- `infer.make_model`: prior_loc, prior_scale
- `infer.predictive_vjp`: num_samples, guide, params
- `infer.svi_evaluate`: loss, alpha
- `infer.svi_evaluate_and_grad`: loss, num_particles, alpha, args
- `infer.svi_run`: loss, alpha
- `infer.svi_run_vjp`: rng_key, loss (refused), num_particles, alpha, stable_update, grad_state, args (refused), init_params (refused)
- `infer.svi_update`: loss, alpha, stable_update

### functions/inspection

- `inspection.partial_dependence`: response_method (refused)
- `inspection.permutation_importance`: n_jobs

### functions/inspection_grid

- `inspection.decision_boundary_grid`: eps (default)

### functions/integrate

- `integrate.cumulative_simpson`: dx, axis
- `integrate.cumulative_trapezoid`: dx
- `integrate.simpson`: dx, axis

### functions/integrate_ivp

- `integrate.odeint`: rtol, atol, h0, hmax, hmin (refused), mxordn (refused), mxords
- `integrate.solve_ivp`: lband (refused), uband, min_step (refused)

### functions/integrate_ode

- `integrate.ode_integrator`: order, min_step, lband, uband, max_order_ns, max_order_s

### functions/integrate_quad

- `integrate.cubature`: rtol, atol, workers
- `integrate.newton_cotes`: equal
- `integrate.nquad`: limlst, epsrel
- `integrate.nsum`: maxterms, tolerances
- `integrate.quad`: limit (refused), maxp1, limlst
- `integrate.quad_vec`: norm, cache_size, limit, workers, points
- `integrate.solve_bvp`: max_nodes
- `integrate.tanhsinh`: atol
- `integrate.tplquad`: epsabs, epsrel

### functions/integrate_solvers

- `integrate.bdf_start`: max_step, rtol, atol, jac, vectorized
- `integrate.dop853_start`: max_step, rtol, atol, vectorized
- `integrate.lsoda_start`: min_step, max_step, rtol, atol, jac, lband, uband, vectorized
- `integrate.ode_dense_evaluate`: max_step, rtol, atol, jac, lband, uband, min_step
- `integrate.ode_step`: nfev, njev, nlu, max_step, rtol, atol, jac, lband, uband, min_step
- `integrate.radau_start`: max_step, rtol, atol, jac, vectorized
- `integrate.rk23_start`: max_step, rtol, atol, vectorized
- `integrate.rk45_start`: max_step, rtol, atol, vectorized

### functions/interpolate_aaa

- `interpolate.aaa_clean_up`: cleanup_tol
- `interpolate.aaa_fit`: rtol, max_terms (refused), clean_up, clean_up_tol

### functions/interpolate_backward

- `interpolate.barycentric_interpolate_backward`: rng
- `interpolate.linear_nd_weights`: rescale, simplex_tolerance
- `interpolate.rbf_interpolator_backward`: smoothing, epsilon, smoothing_points

### functions/interpolate_curves

- `interpolate.generate_knots`: xb, xe, nest (refused), w
- `interpolate.make_splprep`: ub, ue, nest
- `interpolate.splprep`: nest, quiet, w

### functions/interpolate_fields

- `interpolate.barycentric_derivatives`: axis, rng
- `interpolate.barycentric_interpolate`: axis
- `interpolate.barycentric_weights`: rng
- `interpolate.krogh_derivatives`: axis
- `interpolate.krogh_interpolate`: axis
- `interpolate.nearest_nd_interpolator`: rescale
- `interpolate.pade`: n
- `interpolate.rbf_interpolator`: smoothing_points

### functions/interpolate_functions

- `interpolate.akima1d_interpolator`: axis
- `interpolate.cubic_hermite_spline`: axis
- `interpolate.cubic_spline`: axis
- `interpolate.interp`: left, right
- `interpolate.interp1d_values`: copy, assume_sorted
- `interpolate.pchip_interpolate`: axis
- `interpolate.pchip_interpolator`: axis
- `interpolate.ppoly_derivative`: nu
- `interpolate.ppoly_roots`: discontinuity

### functions/interpolate_objects

- `interpolate.clough_tocher_2d_fit`: rescale
- `interpolate.clough_tocher_2d_interpolator`: fill_value, tol, maxiter, rescale, simplex_tolerance
- `interpolate.linear_nd_fit`: rescale

### functions/interpolate_rational

- `interpolate.floater_hormann_interpolate`: axis
- `interpolate.make_splrep`: w (refused)

### functions/interpolate_splines

- `interpolate.insert`: m
- `interpolate.interpolated_univariate_spline_fit`: xb, xe, check_finite, w
- `interpolate.lsq_univariate_spline_fit`: xb, xe, check_finite, w
- `interpolate.make_interp_spline`: check_finite, t
- `interpolate.make_lsq_spline`: axis, check_finite
- `interpolate.make_smoothing_spline`: axis, w
- `interpolate.splantider`: n
- `interpolate.splder`: n (refused)
- `interpolate.splev`: der
- `interpolate.splrep`: xb, xe, task (refused), quiet, w, t
- `interpolate.sproot`: mest
- `interpolate.univariate_spline_fit`: xb, xe, check_finite, w

### functions/interpolate_surfaces

- `interpolate.bisplev`: dx (refused), dy
- `interpolate.bisplrep`: eps, nxest, nyest, quiet, w
- `interpolate.bivariate_spline_evaluate`: dy
- `interpolate.lsq_bivariate_spline_fit`: eps (refused), w, bbox
- `interpolate.lsq_sphere_bivariate_spline_fit`: eps, w
- `interpolate.rect_bivariate_spline_fit`: maxit
- `interpolate.rect_sphere_bivariate_spline_fit`: pole_exact
- `interpolate.smooth_bivariate_spline_fit`: eps, w (refused)
- `interpolate.smooth_sphere_bivariate_spline_fit`: eps, w
- `interpolate.sphere_bivariate_spline_evaluate`: dtheta, dphi
- `interpolate.sphere_bivariate_spline_residual`: w

### functions/interpolate_tensor

- `interpolate.ndbspline_design_matrix`: extrapolate (refused)
- `interpolate.ndppoly`: extrapolate
- `interpolate.ndppoly_integrate`: extrapolate
- `interpolate.ndppoly_integrate_1d`: extrapolate

### functions/io

- `io.hb_read`: content
- `io.loadmat`: appendmat, squeeze_me, content
- `io.mminfo`: content
- `io.mmread`: content
- `io.netcdf_file`: content
- `io.savemat`: appendmat, long_field_names
- `io.whosmat`: appendmat, content

### functions/io_arff

- `io.arff.loadarff`: content

### functions/io_records

- `io.FortranFile`: content
- `io.matfile_version`: appendmat, content
- `io.readsav`: python_dict, content
- `io.varmats_from_mat`: content

### functions/io_wavfile

- `io.wavfile.read`: content
- `io.wavfile.write`: filename

### functions/isotonic

- `isotonic.isotonic_regression`: y_max, sample_weight

### functions/linalg

- `linalg.cho_factor`: overwrite_a, check_finite
- `linalg.cho_solve`: overwrite_b
- `linalg.cholesky`: overwrite_a, check_finite (refused)
- `linalg.det`: overwrite_a, check_finite
- `linalg.eig`: right, overwrite_a, overwrite_b, check_finite (refused), homogeneous_eigvals
- `linalg.eigh`: overwrite_a, overwrite_b, check_finite
- `linalg.eigh_tridiagonal`: check_finite, tol
- `linalg.eigvals`: overwrite_a, overwrite_b, check_finite
- `linalg.eigvalsh`: lower, overwrite_a, overwrite_b, check_finite, subset_by_index
- `linalg.eigvalsh_tridiagonal`: check_finite, tol
- `linalg.hessenberg`: overwrite_a, check_finite
- `linalg.inv`: overwrite_a, check_finite
- `linalg.lstsq`: overwrite_a, overwrite_b, check_finite
- `linalg.lu`: overwrite_a, check_finite
- `linalg.lu_factor`: overwrite_a, check_finite
- `linalg.lu_solve`: lu_and_piv, overwrite_b, check_finite
- `linalg.norm`: check_finite
- `linalg.null_space`: overwrite_a, check_finite
- `linalg.orth`: rcond
- `linalg.orthogonal_procrustes`: check_finite
- `linalg.pinv`: atol (refused), check_finite
- `linalg.qr`: overwrite_a, lwork, check_finite
- `linalg.schur`: lwork, overwrite_a, check_finite
- `linalg.solve`: overwrite_a, overwrite_b, check_finite
- `linalg.solve_triangular`: overwrite_b
- `linalg.svd`: overwrite_a, check_finite
- `linalg.svdvals`: overwrite_a, check_finite

### functions/linalg_balance

- `linalg.matrix_balance`: permute, scale, overwrite_a

### functions/linalg_interpolative

- `linalg.interpolative.estimate_rank`: rng
- `linalg.interpolative.estimate_spectral_norm`: rng
- `linalg.interpolative.svd`: rand, rng

### functions/linalg_matrix

- `linalg.cossin`: compute_u, compute_vh
- `linalg.eig_banded`: eigvals_only, overwrite_a_band, max_ev, check_finite
- `linalg.eigvals_banded`: overwrite_a_band, check_finite
- `linalg.expm_cond`: check_finite
- `linalg.expm_frechet`: check_finite
- `linalg.ldl`: overwrite_a, check_finite
- `linalg.matmul_toeplitz`: check_finite (refused), workers
- `linalg.ordqz`: output, overwrite_a, overwrite_b, check_finite
- `linalg.pinvh`: atol (refused), rtol, check_finite
- `linalg.qr_multiply`: overwrite_a, overwrite_c
- `linalg.qz`: lwork, overwrite_a, overwrite_b, check_finite (refused)
- `linalg.rq`: overwrite_a, lwork, check_finite
- `linalg.rsf2csf`: check_finite
- `linalg.solve_circulant`: caxis (refused)
- `linalg.solve_discrete_are`: balanced

### functions/linalg_structured

- `linalg.cho_solve_banded`: overwrite_b, check_finite
- `linalg.cholesky_banded`: overwrite_ab, check_finite
- `linalg.hadamard`: dtype
- `linalg.invpascal`: exact
- `linalg.ishermitian`: atol, rtol
- `linalg.issymmetric`: rtol
- `linalg.qr_delete`: p (refused), overwrite_qr, check_finite
- `linalg.qr_insert`: rcond, overwrite_qru, check_finite
- `linalg.qr_update`: overwrite_qruv, check_finite
- `linalg.solve_banded`: overwrite_ab, overwrite_b, check_finite
- `linalg.solve_toeplitz`: check_finite
- `linalg.solveh_banded`: overwrite_ab, overwrite_b, check_finite

### functions/linear_model

- `linear_model.enet_path`: eps, n_alphas, copy_X, verbose, return_n_iter, positive, tol
- `linear_model.lars_path`: copy_X, copy_Gram, verbose, positive
- `linear_model.lars_path_gram`: alpha_min, copy_X, eps, copy_Gram, verbose, return_path, return_n_iter, positive
- `linear_model.lasso_path`: copy_X, verbose, positive
- `linear_model.ridge_regression`: verbose, random_state, check_input

### functions/linear_model_omp

- `linear_model.orthogonal_mp`: tol, precompute, copy_X, return_n_iter
- `linear_model.orthogonal_mp_gram`: copy_Gram, copy_Xy, return_path

### functions/lm_byte

- `LanguageModelTrainer.parameter_registry`: shape (refused)

### functions/lm_corpus

- `lm_corpus.prepare`: vocab_size (refused), min_frequency, vocab_sample_bytes, document_bytes, batch_documents

### functions/lm_models

- `models.verify_catalog_entry`: source, cache

### functions/lowbit

- `lowbit.materialize_one`: name
- `lowbit.pack_one`: name
- `lowbit.unpack`: what

### functions/manifold

- `manifold.diffusion_pseudotime`: n_dcs, min_group_size, allow_kendall_tau_shift
- `manifold.locally_linear_embedding`: tol, max_iter, hessian_tol, modified_tol, n_jobs
- `manifold.smacof`: metric, n_init (default), n_jobs, verbose, eps, return_n_iter, normalized_stress
- `manifold.spectral_embedding`: eigen_tol
- `manifold.trustworthiness`: batch_size

### functions/manifoldopt

- `manifoldopt.conjugate_gradient`: orth_value, max_iterations, min_gradient_norm, min_step_size, max_cost_evaluations, contraction_factor, optimism, sufficient_decrease, max_line_search_iterations, initial_step_size, random_state
- `manifoldopt.euclidean`: m
- `manifoldopt.grassmann`: k
- `manifoldopt.nelder_mead`: reflection, expansion, contraction, max_cost_evaluations, random_state, problem, args
- `manifoldopt.particle_swarm`: population_size, nostalgia, social, max_cost_evaluations, random_state, problem, initial_point
- `manifoldopt.positive`: k
- `manifoldopt.special_orthogonal_group`: k
- `manifoldopt.sphere`: m
- `manifoldopt.steepest_descent`: min_gradient_norm, min_step_size, max_cost_evaluations, contraction_factor, optimism, sufficient_decrease, max_line_search_iterations, initial_step_size, random_state
- `manifoldopt.symmetric_positive_definite`: k
- `manifoldopt.trust_regions`: mininner, maxinner, Delta_bar, Delta0, kappa, theta, rho_prime, rho_regularization, max_iterations (refused), random_state
- `manifoldopt.unitary_group`: k

### functions/mcrisk

- `mcrisk.gamma`: q
- `mcrisk.mc_asian`: q (default)
- `mcrisk.rho`: q
- `mcrisk.vega`: q

### functions/medimage

- `adapters.medimage.read_mask`: slice_axis
- `adapters.medimage.read_pairs`: slice_axis
- `adapters.medimage.write_dicom`: series_description
- `adapters.medimage.write_mask`: series_description
- `adapters.medimage.write_nifti`: dtype

### functions/medimg

- `medimg.compute_iou`: include_background
- `medimg.compute_volume_similarity`: include_background
- `medimg.get_confusion_matrix`: include_background (default)
- `medimg.register_affine`: return_history
- `medimg.warp`: prefilter

### functions/metrics

- `metrics.average_precision_score`: pos_label (default)
- `metrics.brier_score_loss`: pos_label
- `metrics.check_scoring`: allow_none, raise_exc
- `metrics.class_likelihood_ratios`: replace_undefined_by, labels
- `metrics.cohen_kappa_score`: replace_undefined_by (refused), labels
- `metrics.confusion_matrix`: labels (refused)
- `metrics.d2_brier_score`: pos_label, labels
- `metrics.d2_log_loss_score`: labels
- `metrics.det_curve`: pos_label
- `metrics.f1_score`: pos_label, zero_division, labels
- `metrics.fbeta_score`: pos_label, zero_division, labels
- `metrics.jaccard_score`: pos_label, zero_division
- `metrics.mean_absolute_percentage_error`: multioutput
- `metrics.mean_squared_log_error`: multioutput
- `metrics.precision_recall_curve`: pos_label
- `metrics.precision_recall_fscore_support`: beta, pos_label, warn_for, zero_division, labels
- `metrics.precision_score`: labels
- `metrics.ranking_report`: pos_label
- `metrics.recall_score`: zero_division
- `metrics.regression_report`: multioutput (default), force_finite
- `metrics.roc_auc_score`: labels
- `metrics.roc_curve`: pos_label
- `metrics.root_mean_squared_log_error`: multioutput
- `metrics.silhouette_samples`: chunksize, w, VI
- `metrics.silhouette_score`: p, chunksize, V, VI
- `metrics.top_k_accuracy_score`: labels

### functions/metrics_pairwise

- `metrics.euclidean_distances`: Y_norm_squared, X_norm_squared
- `metrics.nan_euclidean_distances`: squared, copy
- `metrics.pairwise_distances`: n_jobs, p (refused), w, V, VI
- `metrics.pairwise_distances_argmin`: metric, metric_kwargs, w, V, VI
- `metrics.pairwise_distances_argmin_min`: axis, w, VI
- `metrics.pairwise_distances_chunked`: metric, n_jobs, working_memory (refused), p, Y, w, V, VI
- `metrics.pairwise_kernels`: n_jobs

### functions/metrics_pairwise_named

- `metrics.pairwise.chi2_kernel`: gamma (refused)
- `metrics.pairwise.cosine_similarity`: dense_output
- `metrics.pairwise.linear_kernel`: dense_output

### functions/metrics_reduced

- `metrics.rdist_to_dist`: metric (default), p

### functions/model_selection

- `model_selection.check_cv`: shuffle (refused), random_state (refused)
- `model_selection.split_descriptor`: groups
- `model_selection.train_test_split`: train_size

### functions/model_selection_cv

- `model_selection.cross_val_predict`: n_jobs, verbose, pre_dispatch, groups
- `model_selection.cross_val_score`: n_jobs, verbose, pre_dispatch
- `model_selection.cross_validate`: verbose, params, pre_dispatch, groups
- `model_selection.learning_curve`: n_jobs, pre_dispatch, verbose, shuffle, random_state, params, groups
- `model_selection.permutation_test_score`: n_jobs, verbose, params
- `model_selection.validation_curve`: n_jobs, pre_dispatch, verbose, params, groups

### functions/model_verify

- `verification.model`: path (refused), inputs, expect (refused), no_sidecar

### functions/ndimage

- `ndimage.affine_transform`: output
- `ndimage.binary_closing`: origin, border_value (refused), brute_force, axes, structure, mask, output
- `ndimage.binary_dilation`: border_value, origin, brute_force, structure (refused), output
- `ndimage.binary_erosion`: iterations, brute_force, axes, mask, output
- `ndimage.binary_fill_holes`: output
- `ndimage.binary_opening`: iterations, origin, border_value, brute_force, axes, mask, output
- `ndimage.label`: structure
- `ndimage.map_coordinates`: prefilter, output
- `ndimage.spline_filter`: output
- `ndimage.spline_filter1d`: axis (refused), output
- `ndimage.zoom`: cval, prefilter, grid_mode

### functions/ndimage_binary

- `ndimage.binary_hit_or_miss`: origin1, origin2, axes, output, structure2
- `ndimage.binary_propagation`: border_value, origin, axes, output, structure

### functions/ndimage_callables

- `ndimage.generic_filter`: output
- `ndimage.generic_filter1d`: cval, origin, output, extra_arguments
- `ndimage.generic_laplace`: axes, output, extra_arguments
- `ndimage.geometric_transform`: prefilter, output
- `ndimage.vectorized_filter`: cval (refused), origin, axes, output

### functions/ndimage_distance

- `ndimage.distance_transform_bf`: return_distances, distances, indices
- `ndimage.distance_transform_cdt`: return_distances, distances, indices

### functions/ndimage_filters

- `ndimage.black_tophat`: mode, cval, origin, axes, footprint, structure, output
- `ndimage.convolve`: cval, origin, axes, output
- `ndimage.convolve1d`: axis, mode, cval, origin, output
- `ndimage.correlate`: cval, origin, axes, output
- `ndimage.correlate1d`: axis, origin (refused)
- `ndimage.gaussian_filter`: truncate, axes, output
- `ndimage.gaussian_filter1d`: axis, output
- `ndimage.gaussian_gradient_magnitude`: mode, cval, truncate, output
- `ndimage.gaussian_laplace`: cval, axes, truncate, output
- `ndimage.generic_gradient_magnitude`: cval, axes, output
- `ndimage.grey_closing`: mode, cval, origin, axes, footprint, structure, output
- `ndimage.grey_dilation`: mode, cval, origin, axes, footprint, output
- `ndimage.grey_erosion`: mode, cval, origin, axes, footprint, output
- `ndimage.grey_opening`: mode, cval, origin, axes, footprint, structure, output
- `ndimage.laplace`: axes, output
- `ndimage.maximum_filter`: mode, cval, axes, footprint, output
- `ndimage.maximum_filter1d`: axis, origin, output
- `ndimage.median_filter`: cval, origin, footprint, output
- `ndimage.minimum_filter`: mode, cval, origin, axes, output
- `ndimage.minimum_filter1d`: axis, cval, origin, output
- `ndimage.morphological_gradient`: mode, cval, origin, axes, footprint, structure, output
- `ndimage.morphological_laplace`: mode, cval, origin, axes, footprint, structure, output
- `ndimage.percentile_filter`: mode, cval, origin, axes, footprint, output
- `ndimage.prewitt`: axis, cval, output
- `ndimage.rank_filter`: cval, origin, axes, footprint, output
- `ndimage.sobel`: axis, cval, output
- `ndimage.uniform_filter`: cval, axes, output
- `ndimage.uniform_filter1d`: axis, mode, cval, origin, output
- `ndimage.white_tophat`: mode, cval, origin, axes, footprint, structure, output

### functions/ndimage_fourier

- `ndimage.fourier_ellipsoid`: n, axis, output
- `ndimage.fourier_gaussian`: axis, output
- `ndimage.fourier_shift`: n, axis, output
- `ndimage.fourier_uniform`: n, axis, output

### functions/ndimage_geometry

- `ndimage.rotate`: mode, cval, prefilter, output
- `ndimage.shift`: prefilter, output

### functions/ndimage_measure

- `ndimage.minimum_position`: index, labels

### functions/ndimage_objects

- `ndimage.find_objects`: max_label
- `ndimage.watershed_ift`: structure, output

### functions/neighbors

- `neighbors.kneighbors_graph`: metric (refused), p, include_self, n_jobs
- `neighbors.radius_neighbors_graph`: p, include_self, n_jobs

### functions/neuralops

- `neuralops.deeponet`: activation
- `neuralops.deeponet_backward`: activation (default)
- `neuralops.gat_conv`: heads (refused), concat, negative_slope
- `neuralops.gat_conv_backward`: heads, concat, add_self_loops
- `neuralops.gcn_conv`: improved, edge_weight
- `neuralops.gcn_conv_backward`: improved, edge_weight
- `neuralops.gin_conv`: eps
- `neuralops.gin_conv_backward`: eps

### functions/nn_init

- `nn.init.dirac_`: groups (refused)
- `nn.init.kaiming_normal_`: a
- `nn.init.kaiming_uniform_`: nonlinearity
- `nn.init.trunc_normal_`: mean, std (refused)
- `nn.init.uniform_`: b (refused)
- `nn.init.xavier_normal_`: gain

### functions/nn_ops

- `ops.gradcheck`: expected, eps, atol, rtol, seed

### functions/nn_training_top

- `clip_grad_norm_`: error_if_nonfinite

### functions/odr

- `odr.make_data`: wd (refused)
- `odr.make_model`: fjacb, fjacd, extra_args
- `odr.make_real_data`: fix
- `odr.odr`: taufac, partol, we, wd, ifixx, ifixb, sclb, scld, work, delta0
- `odr.odr_vjp`: fjacb, fjacd, taufac, partol, maxit, ifixx, ifixb, sclb, scld, work, delta0
- `odr.restart_odr`: job, ndigit, taufac, partol, maxit, beta0, delta0, ifixb, ifixx, stpb, stpd, sclb, scld, work
- `odr.run_odr`: ndigit, taufac, partol, delta0, ifixx, stpb, stpd, sclb, scld
- `odr.set_job`: fit_type, deriv, del_init

### functions/optimize

- `optimize.milp`: options (refused)
- `optimize.minimize`: jac (refused), hess_min_curvature (refused), hess_min_denominator (refused), hess_init_matrix
- `optimize.solve_qp`: rho (refused), sigma (refused), alpha (refused), eps_prim_inf, eps_dual_inf, adaptive_rho_interval (refused), adaptive_rho_tolerance (refused), verbose (refused)

### functions/optimize_elementwise

- `optimize.elementwise.bracket_minimum`: xl0, xr0, xmin, factor
- `optimize.elementwise.bracket_root`: xmin, factor (refused)
- `optimize.elementwise.find_minimum`: tolerances (refused)

### functions/optimize_global

- `optimize.basinhopping`: T, interval, niter_success, rng, target_accept_rate, stepwise_factor, tol, maxiter
- `optimize.differential_evolution`: tol, x0, constraints_ub
- `optimize.direct`: eps, maxfun, locally_biased, f_min, f_min_rtol, vol_tol, len_tol (refused)
- `optimize.dual_annealing`: initial_temp, restart_temp_ratio (refused), visit, accept, maxfun, tol, local_maxiter
- `optimize.shgo`: maxiter, constraints_ub

### functions/optimize_lsq

- `optimize.curve_fit`: check_finite, ftol, xtol, gtol, maxfev, loss, f_scale
- `optimize.least_squares`: ftol, xtol, gtol
- `optimize.nnls`: maxiter (refused)

### functions/optimize_names

- `optimize.anderson`: iter, w0, M, maxiter, f_tol, f_rtol, x_tol, x_rtol
- `optimize.brenth`: xtol, rtol, maxiter, disp
- `optimize.broyden1`: maxiter (refused), f_tol, f_rtol, x_tol, x_rtol
- `optimize.broyden2`: iter, maxiter, f_tol, f_rtol, x_tol, x_rtol
- `optimize.diagbroyden`: iter, maxiter, f_tol, f_rtol, x_tol, x_rtol
- `optimize.excitingmixing`: iter, alphamax, maxiter, f_tol, f_rtol, x_tol, x_rtol
- `optimize.linearmixing`: iter, maxiter, f_tol, f_rtol, x_tol, x_rtol
- `optimize.newton_krylov`: iter, inner_maxiter, outer_k, maxiter, f_rtol, x_tol, x_rtol
- `optimize.ridder`: xtol, rtol, maxiter, disp
- `optimize.toms748`: rtol

### functions/optimize_older

- `optimize.bracket`: grow_limit, maxiter
- `optimize.brent`: tol, maxiter
- `optimize.fmin`: xtol, ftol, maxiter
- `optimize.fmin_bfgs`: fprime, gtol, norm, epsilon, maxiter, xrtol, c1, c2, hess_inv0
- `optimize.fmin_cg`: fprime, gtol, norm, epsilon, maxiter, c1, c2
- `optimize.fmin_cobyla`: rhobeg, rhoend, maxfun, catol
- `optimize.fmin_l_bfgs_b`: fprime, approx_grad, m, factr (refused), pgtol, epsilon, maxfun, maxiter, maxls
- `optimize.fmin_ncg`: fprime, avextol, c1, c2
- `optimize.fmin_powell`: xtol, ftol, maxiter, maxfun, direc
- `optimize.fmin_slsqp`: f_ieqcons, fprime, iter (refused), acc, epsilon, bounds
- `optimize.fmin_tnc`: fprime, approx_grad, epsilon, messages, maxCGit, maxfun, eta, stepmx, accuracy, fmin, ftol, xtol, pgtol, rescale, scale, offset
- `optimize.fminbound`: xtol, maxfun
- `optimize.golden`: tol, maxiter, brack
- `optimize.leastsq`: Dfun, col_deriv, ftol, xtol, gtol, maxfev, epsfcn, diag

### functions/optimize_quasi_newton

- `optimize.bfgs_update`: min_curvature
- `optimize.sr1_update`: min_denominator, first, approx

### functions/optimize_root

- `optimize.fixed_point`: xtol, maxiter
- `optimize.fsolve`: fprime, col_deriv, xtol, maxfev, factor, diag
- `optimize.root`: inner_M (refused), diag

### functions/optimize_scalar

- `optimize.bisect`: xtol, rtol, maxiter (refused), disp
- `optimize.brentq`: xtol, rtol, maxiter, full_output (refused), disp
- `optimize.minimize_scalar`: tol, options
- `optimize.newton`: tol, maxiter, rtol, disp
- `optimize.root_scalar`: x1, xtol, rtol, maxiter, options

### functions/optimize_tools

- `optimize.check_grad`: grad, rng
- `optimize.line_search`: myfprime, old_fval, c1 (refused), c2, amax, maxiter, gfk
- `optimize.lsq_linear`: tol, max_iter
- `optimize.quadratic_assignment`: P0

### functions/ot_da

- `ot.da.emd_transport_fit_transform`: metric, norm, limit_max, max_iter, ys, yt
- `ot.da.sinkhorn_transport_fit_transform`: reg_e, method, max_iter, tol, metric, norm, out_of_sample_map, limit_max, ys, yt

### functions/pce

- `pce.Corr`: dist
- `pce.Cov`: dist
- `pce.Kurt`: dist
- `pce.Perc`: dist
- `pce.Perc_backward`: seed
- `pce.Sens_m2`: dist
- `pce.Sens_t`: dist
- `pce.Skew`: dist
- `pce.Std`: dist
- `pce.Var`: dist
- `pce.generate_expansion_backward`: normed, cross_truncation
- `pce.generate_quadrature_backward`: growth

### functions/pde

- `pde.advection`: dx
- `pde.spectral_burgers`: length
- `pde.spectral_heat`: length (default)
- `pde.wave`: dx, bc_value

### functions/pde_backward

- `pde.advection_backward`: dx, bc, bc_value, checkpoint_every
- `pde.heat_backward`: dx
- `pde.wave_backward`: dx, bc, bc_value, coefficient

### functions/pharmacometrics

- `pharmacometrics.simulate`: route, max_step, first_step, max_steps, max_ss_iter
- `pharmacometrics.vpc`: pred_corr_lower_bnd, uloq

### functions/pharmadev

- `pharmadev.bioequivalence`: theta2
- `pharmadev.drm`: max_it (refused), rel_tol
- `pharmadev.nca`: adj_r_squared_factor
- `pharmadev.pbpk_simulate`: max_step, first_step, dense_output, max_steps, ss_atol, max_ss_iter

### functions/portfolio

- `portfolio.max_sharpe`: eps_abs, eps_rel, max_iter
- `portfolio.mean_variance`: budget, risk_free_rate, eps_abs, eps_rel, max_iter
- `portfolio.min_variance`: budget, risk_free_rate, eps_abs (refused), eps_rel (refused)
- `portfolio.risk_parity`: tol (refused)

### functions/portfolio_cvar

- `portfolio.cvar_efficient_frontier`: weight_bounds, budget, market_neutral, A_ub, b_ub
- `portfolio.cvar_efficient_return`: weight_bounds, budget, market_neutral, A_ub, b_ub
- `portfolio.cvar_efficient_risk`: weight_bounds, budget, market_neutral, A_ub, b_ub
- `portfolio.min_cvar`: weight_bounds (refused), budget, market_neutral, A_ub, b_ub

### functions/prep

- `rank_genes_groups`: n_genes (refused), rankby_abs, estimator (refused)

### functions/preprocessing

- `preprocessing.binarize`: copy
- `preprocessing.label_binarize`: neg_label
- `preprocessing.maxabs_scale`: copy
- `preprocessing.minmax_scale`: copy
- `preprocessing.normalize`: copy
- `preprocessing.power_transform`: standardize, copy
- `preprocessing.quantile_transform`: ignore_implicit_zeros, subsample, copy
- `preprocessing.robust_scale`: with_centering, with_scaling, quantile_range, copy, unit_variance
- `preprocessing.scale`: with_mean, with_std, copy

### functions/recipe_run

- `verification.recipe`: against, record_out, save, library, result_only

### functions/resample

- `resample.monte_carlo_integrate`: i_first

### functions/runtime

- `digest`: items
- `resident_stats`: scope

### functions/scorecard

- `characteristic_stability_index`: strategy, eps
- `logistic_inference`: alpha (default)
- `population_stability_index`: eps
- `scorecard_points`: reverse_scorecard, rounding
- `woe_binning`: min_prebin_size (default), min_bin_n_nonevent, max_bin_n_nonevent, min_bin_n_event, max_bin_n_event, time_limit, verbose
- `woe_transform`: show_digits, check_input

### functions/sde

- `sde.brownian_interval`: t0, t1
- `sde.sdeint`: dt_min, checkpoint_every, full_output
- `sde.sdeint_vjp`: adaptive, rtol, atol, dt_min

### functions/sensitivity_analyze

- `sensitivity.analyze.delta`: conf_level
- `sensitivity.analyze.delta_backward`: seed
- `sensitivity.analyze.dgsm`: conf_level, seed
- `sensitivity.analyze.fast`: conf_level, seed
- `sensitivity.analyze.ff`: seed
- `sensitivity.analyze.hdmr_backward`: R, seed
- `sensitivity.analyze.morris`: conf_level, num_levels, seed
- `sensitivity.analyze.pawn`: seed
- `sensitivity.analyze.rbd_fast`: conf_level, seed
- `sensitivity.analyze.sobol`: conf_level, seed

### functions/sensitivity_sample

- `sensitivity.sample.ff`: seed
- `sensitivity.sample.finite_diff`: seed
- `sensitivity.sample.sobol`: seed

### functions/signal

- `signal.cheby1`: analog
- `signal.cheby2`: analog (refused), fs
- `signal.coherence`: fs, nfft, axis
- `signal.csd`: fs, axis
- `signal.cusum`: axis
- `signal.cwt`: sampling_period, axis
- `signal.detrend`: overwrite_data
- `signal.filtfilt`: axis
- `signal.idwt`: axis
- `signal.istft`: fs, nfft, time_axis, freq_axis, scaling
- `signal.resample_poly`: cval
- `signal.spectrogram`: nfft, return_onesided
- `signal.stft`: fs, detrend (refused), axis
- `signal.upfirdn`: axis, cval
- `signal.wavedec`: axis
- `signal.waverec`: axis

### functions/signal_cross

- `signal.coherence_multitaper`: t0, fmin, fmax, tmin, tmax
- `signal.csd_array_multitaper`: t0, fmin, fmax, tmin (refused), tmax (refused), ch_names, n_fft (refused), adaptive, projs, n_jobs, max_iter, verbose
- `signal.multitaper_jackknife`: normalization
- `signal.tfr_array_multitaper`: use_fft, decim, n_jobs, verbose

### functions/signal_extra

- `signal.cspline2d`: lamb, precision
- `signal.dbode`: n, s3, s4
- `signal.dfreqresp`: n, whole
- `signal.find_peaks_cwt`: max_distances, gap_thresh, min_length, min_snr, noise_perc, window_size
- `signal.findfreqs`: kind
- `signal.firwin_2d`: fs, scale
- `signal.iircomb`: fs, pass_zero
- `signal.iirnotch`: fs
- `signal.iirpeak`: fs
- `signal.place_poles`: rtol, maxiter
- `signal.qspline1d`: lamb (refused)
- `signal.qspline2d`: lamb, precision
- `signal.symiirorder2`: precision

### functions/signal_filters

- `signal.bessel`: output, fs
- `signal.buttord`: fs
- `signal.cheb1ord`: fs
- `signal.cheb2ord`: fs
- `signal.ellip`: btype, output, fs
- `signal.ellipord`: fs
- `signal.firls`: fs
- `signal.firwin2`: fs
- `signal.iirdesign`: output, fs
- `signal.remez`: fs
- `signal.ss2zpk`: input
- `signal.tf2sos`: analog

### functions/signal_more

- `signal.argrelextrema`: order (refused)
- `signal.argrelmax`: axis
- `signal.argrelmin`: axis, order
- `signal.check_NOLA`: tol
- `signal.czt`: axis
- `signal.dimpulse`: x0, s3, s4
- `signal.dlsim`: x0, s3, s4
- `signal.envelope`: bp_low, bp_high, n_out (refused), axis
- `signal.find_peaks`: wlen, rel_height
- `signal.hilbert`: axis
- `signal.hilbert2`: N (refused), axes
- `signal.impulse`: X0
- `signal.lsim`: interp
- `signal.max_len_seq`: state (refused), taps
- `signal.oaconvolve`: axes
- `signal.peak_prominences`: wlen (refused)
- `signal.peak_widths`: wlen
- `signal.resample`: axis
- `signal.step`: X0, N
- `signal.zoom_fft`: fs, axis

### functions/signal_objects

- `signal.czt_apply`: axis
- `signal.zoom_fft_apply`: m, endpoint, axis
- `signal.zoom_fft_apply_points`: m

### functions/signal_samples

- `signal.chirp`: phi
- `signal.freqz`: whole, fs, include_nyquist
- `signal.freqz_sos`: whole, fs
- `signal.freqz_zpk`: whole, fs
- `signal.group_delay`: whole, fs
- `signal.savgol_filter`: deriv, delta, cval
- `signal.sosfreqz`: whole, fs

### functions/signal_short_time

- `signal.short_time_fft`: phase_shift, dual_win
- `signal.short_time_istft`: f_axis, t_axis
- `signal.short_time_spectrogram`: k_offset, axis, y
- `signal.short_time_stft`: k_offset, axis
- `signal.stft_extent`: center_bins
- `signal.stft_from_dual`: phase_shift
- `signal.stft_from_win_equals_dual`: phase_shift
- `signal.stft_from_window`: symmetric_win, mfft, phase_shift
- `signal.stft_p_range`: p0, p1 (refused)
- `signal.stft_t`: p0, p1

### functions/signal_spectral

- `signal.lombscargle`: precenter
- `signal.lombscargle_false_alarm_probability`: n_bootstraps, random_seed
- `signal.lombscargle_model`: precenter, weights
- `signal.multitaper_ftest`: remove_dc
- `signal.psd_array_multitaper`: fmin, fmax, normalization, output, n_jobs, max_iter, verbose

### functions/signal_systems

- `signal.system_bode`: n, zeros, poles, gain, A, B, C, D, dt
- `signal.system_difference`: other_dt, dt
- `signal.system_discrete_states`: third, fourth, dt
- `signal.system_divided`: dt
- `signal.system_freqresp`: n, whole, zeros, poles, gain, A, B, C, D, dt
- `signal.system_impulse`: X0, zeros, poles, gain
- `signal.system_negated`: dt
- `signal.system_offset`: dt
- `signal.system_offset_from`: dt
- `signal.system_offset_less`: dt
- `signal.system_output`: X0, zeros, poles, gain, A, B, C, D
- `signal.system_parallel`: other_dt (refused), dt (refused)
- `signal.system_scaled`: dt
- `signal.system_scaled_output`: dt
- `signal.system_ss_to_discrete`: dt
- `signal.system_states`: third, fourth
- `signal.system_step`: X0, N, A, B, C, D, dt
- `signal.system_tf`: dt
- `signal.system_tf_to_discrete`: dt
- `signal.system_to_ss`: zeros, poles, gain, A, B, C, D
- `signal.system_to_tf`: input, num, den
- `signal.system_to_zpk`: input, zeros, poles, gain, A, B, C, D
- `signal.system_zpk_to_discrete`: dt

### functions/signal_window_functions

- `signal.windows.barthann`: sym
- `signal.windows.bartlett`: sym
- `signal.windows.blackman`: sym
- `signal.windows.blackmanharris`: sym
- `signal.windows.bohman`: sym
- `signal.windows.boxcar`: sym
- `signal.windows.chebwin`: sym
- `signal.windows.cosine`: sym
- `signal.windows.flattop`: sym
- `signal.windows.gaussian`: sym
- `signal.windows.general_cosine`: sym
- `signal.windows.general_gaussian`: sym
- `signal.windows.general_hamming`: sym
- `signal.windows.hamming`: sym
- `signal.windows.kaiser`: sym
- `signal.windows.kaiser_bessel_derived`: sym
- `signal.windows.lanczos`: sym
- `signal.windows.nuttall`: sym
- `signal.windows.parzen`: sym
- `signal.windows.taylor`: sym
- `signal.windows.triang`: sym
- `signal.windows.tukey`: sym

### functions/signal_windows

- `signal.windows.dpss`: sym, norm (refused), return_ratios

### functions/sindy

- `sindy.constrained_sr3`: relax_coeff_nu
- `sindy.ensemble_optimizer`: n_subset, n_candidates_to_drop (default), random_state
- `sindy.finite_difference`: order, is_uniform
- `sindy.fit_model`: t_default, initial_guess
- `sindy.fit_model_vjp`: t_default, discrete_time, t, u, optimizer, differentiation_method, lengths, initial_guess
- `sindy.fourier_library`: include_sin
- `sindy.frols`: normalize_columns, copy_X, max_iter
- `sindy.library_transform`: u
- `sindy.model_equations`: n_control_features
- `sindy.model_feature_names`: feature_names, n_control_features, feature_library
- `sindy.model_program`: n_control_features
- `sindy.pde_library`: include_bias, include_interaction
- `sindy.predict_model`: u
- `sindy.predict_model_vjp`: u, feature_library
- `sindy.score_model`: t_default, discrete_time, t, u, differentiation_method, lengths
- `sindy.score_model_vjp`: t_default, discrete_time, t, u, feature_library, differentiation_method, lengths
- `sindy.simulate_model`: rtol, atol
- `sindy.sindy_derivative`: s (default), order, periodic, axis
- `sindy.smoothed_finite_difference`: order, d, axis, is_uniform, drop_endpoints, periodic
- `sindy.sparse_regression_vjp`: initial_guess
- `sindy.spectral_derivative`: d, axis
- `sindy.sr3`: trimming_step_size, copy_X, unbias
- `sindy.ssr`: max_iter, normalize_columns, copy_X
- `sindy.stlsq`: max_iter, copy_X

### functions/single_cell

- `adapters.single_cell.category_codes`: missing_text
- `adapters.single_cell.name_positions`: missing_text
- `adapters.single_cell.run`: container_type, modalities, contents

### functions/sparse_arrays

- `sparse.array_asformat`: fresh
- `sparse.array_bsr`: dtype, copy, shape
- `sparse.array_coo`: dtype, copy, shape
- `sparse.array_csc`: dtype, copy, shape
- `sparse.array_csr`: dtype, copy
- `sparse.array_dia`: dtype, copy, shape
- `sparse.array_dok`: dtype, copy, shape
- `sparse.array_lil`: dtype, copy, shape
- `sparse.array_min`: explicit
- `sparse.array_tobsr`: fresh
- `sparse.array_tocoo`: fresh
- `sparse.array_tocsc`: fresh
- `sparse.array_tocsr`: fresh
- `sparse.array_todia`: fresh
- `sparse.array_todok`: fresh
- `sparse.array_tolil`: fresh

### functions/sparse_construct

- `sparse.block_array`: dtype
- `sparse.block_diag`: dtype
- `sparse.bmat`: dtype
- `sparse.diags`: dtype
- `sparse.diags_array`: dtype
- `sparse.eye`: dtype
- `sparse.eye_array`: n
- `sparse.hstack`: dtype
- `sparse.permute_dims`: copy
- `sparse.rand`: dtype
- `sparse.random`: dtype
- `sparse.random_array`: dtype
- `sparse.tril`: k
- `sparse.vstack`: dtype

### functions/sparse_linalg

- `sparse.linalg.expm_multiply`: traceA

### functions/sparse_linalg_block

- `sparse.linalg.funm_multiply_krylov`: atol (refused), rtol, max_restarts (refused)

### functions/sparse_linalg_direct

- `sparse.linalg.onenormest`: itmax (refused)
- `sparse.linalg.spilu`: panel_size
- `sparse.linalg.splu`: panel_size
- `sparse.linalg.spsolve`: use_umfpack
- `sparse.linalg.spsolve_triangular`: overwrite_A, overwrite_b

### functions/sparse_linalg_multigrid

- `sparse.linalg.ruge_stuben_hierarchy`: max_levels, theta (default), degree, random_state
- `sparse.linalg.smoothed_aggregation_hierarchy`: max_levels, iterations, degree, random_state

### functions/sparse_linalg_operator

- `sparse.linalg.linear_operator`: dtype
- `sparse.linalg.operator_apply_adjoint`: args

### functions/sparse_linalg_solvers

- `sparse.linalg.bicg`: rtol, atol, x0
- `sparse.linalg.bicgstab`: rtol, atol, M, args
- `sparse.linalg.cgs`: rtol, atol, x0, M, args
- `sparse.linalg.eigs`: maxiter, tol, rng
- `sparse.linalg.eigsh`: maxiter, tol, rng
- `sparse.linalg.gcrotmk`: rtol, atol, x0, args
- `sparse.linalg.gmres`: rtol, atol, x0, M
- `sparse.linalg.lgmres`: rtol, atol, x0, M, args, outer_Av
- `sparse.linalg.lsmr`: atol, btol, conlim (refused), maxiter
- `sparse.linalg.lsqr`: atol, btol, conlim, iter_lim
- `sparse.linalg.minres`: rtol, M (refused)
- `sparse.linalg.qmr`: rtol, atol, args
- `sparse.linalg.svds`: tol, rng
- `sparse.linalg.tfqmr`: rtol, atol, x0, args

### functions/spatial

- `spatial.distance.pdist`: p, out, w, V, VI
- `spatial.distance.squareform`: checks

### functions/spatial_checks

- `spatial.distance.directed_hausdorff`: rng
- `spatial.distance.is_valid_dm`: throw (refused), name
- `spatial.distance.is_valid_y`: throw, name

### functions/spatial_geometry

- `spatial.SphericalVoronoi`: threshold (refused)
- `spatial.distance_matrix`: threshold

### functions/spatial_kdtree

- `spatial.kdtree_count_neighbors`: p, leafsize, compact_nodes, copy_data, balanced_tree, boxsize
- `spatial.kdtree_query`: eps, p (refused), workers, compact_nodes, copy_data, balanced_tree
- `spatial.kdtree_query_ball_point`: p, eps, workers, return_sorted, compact_nodes, copy_data, balanced_tree
- `spatial.kdtree_query_ball_tree`: p, eps, leafsize, compact_nodes, copy_data, balanced_tree, boxsize
- `spatial.kdtree_query_pairs`: p, eps, leafsize, compact_nodes, copy_data, balanced_tree
- `spatial.kdtree_sparse_distance_matrix`: leafsize, compact_nodes, copy_data, balanced_tree, boxsize

### functions/spatial_plots

- `spatial.voronoi_plot_2d`: furthest_site

### functions/spatial_points

- `spatial.geometric_slerp`: tol
- `spatial.minkowski_distance`: p

### functions/spatial_rectangle

- `spatial.rectangle_max_distance_point`: p (default)
- `spatial.rectangle_max_distance_rectangle`: p (default)

### functions/spatial_transform

- `spatial.transform.rigid_transform_as_dual_quat`: scalar_first
- `spatial.transform.rigid_transform_from_dual_quat`: scalar_first
- `spatial.transform.rigid_transform_from_matrix`: normalize, copy
- `spatial.transform.rigid_transform_identity`: shape
- `spatial.transform.rigid_transform_mean`: axis
- `spatial.transform.rotation_apply`: inverse
- `spatial.transform.rotation_as_davenport`: degrees, suppress_warnings
- `spatial.transform.rotation_as_euler`: suppress_warnings
- `spatial.transform.rotation_create_group`: axis
- `spatial.transform.rotation_from_matrix`: assume_valid
- `spatial.transform.rotation_from_quat`: normalize
- `spatial.transform.rotation_identity`: shape
- `spatial.transform.rotation_random`: shape
- `spatial.transform.rotation_reduce`: right

### functions/spatial_vectors

- `spatial.distance.braycurtis`: w
- `spatial.distance.canberra`: w
- `spatial.distance.chebyshev`: w
- `spatial.distance.correlation`: w
- `spatial.distance.cosine`: w
- `spatial.distance.minkowski`: w
- `spatial.distance.sqeuclidean`: w

### functions/special

- `special.digamma`: out, where
- `special.entr`: out, where
- `special.erf`: out, where
- `special.erfc`: out, where
- `special.expm1`: out, where
- `special.gammaln`: out, where
- `special.i0`: out, where
- `special.log1p`: out, where
- `special.log_expit`: out, where
- `special.logit`: out, where
- `special.ndtr`: out, where
- `special.ndtri`: out, where
- `special.psi`: out, where
- `special.rel_entr`: out, where
- `special.softplus`: out, where
- `special.xlog1py`: out, where
- `special.xlogy`: out, where
- `special.zeta`: out

### functions/special_bessel_more

- `special.airy`: out, where
- `special.airye`: out, where
- `special.h1vp`: n
- `special.h2vp`: n
- `special.hankel1`: out, where
- `special.hankel1e`: out, where
- `special.hankel2`: out, where
- `special.hankel2e`: out, where
- `special.ivp`: n (default)
- `special.kvp`: n
- `special.modstruve`: out, where
- `special.struve`: out, where
- `special.yvp`: n

### functions/special_distribution

- `special.bdtr`: out, where
- `special.bdtrc`: out, where
- `special.bdtri`: out, where
- `special.boxcox`: out, where
- `special.boxcox1p`: out, where
- `special.inv_boxcox`: out, where
- `special.inv_boxcox1p`: out, where
- `special.kolmogi`: out, where
- `special.kolmogorov`: out, where
- `special.lambertw`: tol
- `special.nbdtr`: out, where
- `special.nbdtrc`: out, where
- `special.nbdtri`: out, where
- `special.owens_t`: out, where
- `special.pdtr`: out, where
- `special.pdtrc`: out, where
- `special.pdtri`: out, where
- `special.smirnov`: out, where
- `special.smirnovi`: out, where
- `special.wrightomega`: out, where
- `special.zetac`: out, where

### functions/special_elementwise

- `special.agm`: out, where
- `special.beta`: out, where
- `special.betaln`: out, where
- `special.binom`: out, where
- `special.cbrt`: out, where
- `special.cosdg`: out, where
- `special.cosm1`: out, where
- `special.cotdg`: out, where
- `special.dawsn`: out, where
- `special.erfcinv`: out, where
- `special.erfi`: out, where
- `special.erfinv`: out, where
- `special.exp1`: out, where
- `special.exp10`: out, where
- `special.exp2`: out, where
- `special.expi`: out, where
- `special.expn`: out, where
- `special.exprel`: out, where
- `special.factorial2`: exact (refused)
- `special.fresnel`: out, where
- `special.gamma`: out, where
- `special.gammasgn`: out, where
- `special.huber`: out, where
- `special.kl_div`: out, where
- `special.loggamma`: out, where
- `special.poch`: out, where
- `special.powm1`: out, where
- `special.pseudo_huber`: out, where
- `special.radian`: out, where
- `special.rgamma`: out, where
- `special.round`: out, where
- `special.shichi`: out, where
- `special.sici`: out, where
- `special.sindg`: out, where
- `special.spence`: out, where
- `special.tandg`: out, where
- `special.voigt_profile`: out, where
- `special.wofz`: out, where

### functions/special_elementwise_bessel

- `special.i0e`: out, where
- `special.i1`: out, where
- `special.i1e`: out, where
- `special.iv`: out, where
- `special.ive`: out, where
- `special.j0`: out, where
- `special.j1`: out, where
- `special.jn`: out, where
- `special.jv`: out, where
- `special.jve`: out, where
- `special.k0`: where
- `special.k0e`: out, where
- `special.k1`: out, where
- `special.k1e`: out, where
- `special.kn`: out, where
- `special.kv`: out, where
- `special.kve`: out, where
- `special.y0`: out, where
- `special.y1`: out, where
- `special.yn`: out, where
- `special.yv`: out, where
- `special.yve`: out, where

### functions/special_elliptic

- `special.ellipe`: out, where
- `special.ellipeinc`: out, where
- `special.ellipj`: out, where
- `special.ellipk`: out, where
- `special.ellipkinc`: out, where
- `special.ellipkm1`: out, where
- `special.elliprc`: out, where
- `special.elliprd`: out, where
- `special.elliprf`: out, where
- `special.elliprg`: out, where
- `special.elliprj`: out, where

### functions/special_hypergeometric

- `special.hyp0f1`: out, where
- `special.hyp1f1`: out, where
- `special.hyp2f1`: out, where
- `special.hyperu`: out, where

### functions/special_kelvin

- `special.bei`: out, where
- `special.beip`: out, where
- `special.ber`: out, where
- `special.berp`: out, where
- `special.besselpoly`: out, where
- `special.it2i0k0`: out, where
- `special.it2j0y0`: out, where
- `special.it2struve0`: out, where
- `special.iti0k0`: out, where
- `special.itj0y0`: out, where
- `special.itmodstruve0`: out, where
- `special.itstruve0`: out, where
- `special.kei`: out, where
- `special.keip`: out, where
- `special.kelvin`: out, where
- `special.ker`: out, where
- `special.kerp`: out, where

### functions/special_legendre

- `special.assoc_legendre_p_all`: norm, diff_n, branch_cut
- `special.lpmv`: out, where
- `special.sph_harm_y_all`: diff_n
- `special.sph_legendre_p_all`: diff_n

### functions/special_more

- `special.bdtrik`: out, where
- `special.bdtrin`: out, where
- `special.btdtria`: out, where
- `special.btdtrib`: out, where
- `special.chdtriv`: out, where
- `special.chndtr`: out, where
- `special.chndtridf`: out, where
- `special.chndtrinc`: out, where
- `special.chndtrix`: out, where
- `special.ellip_harm`: signn (default)
- `special.fdtridfd`: out, where
- `special.gdtria`: out, where
- `special.gdtrib`: out, where
- `special.gdtrix`: out, where
- `special.itairy`: out, where
- `special.log_ndtr`: out, where
- `special.log_wright_bessel`: out, where
- `special.mathieu_modcem1`: out, where
- `special.mathieu_modcem2`: out, where
- `special.mathieu_modsem1`: out, where
- `special.mathieu_modsem2`: out, where
- `special.modfresnelm`: out, where
- `special.modfresnelp`: out, where
- `special.nbdtrik`: out, where
- `special.nbdtrin`: out, where
- `special.ncfdtr`: out, where
- `special.ncfdtri`: out, where
- `special.ncfdtridfd`: out, where
- `special.ncfdtridfn`: out, where
- `special.ncfdtrinc`: out, where
- `special.nctdtr`: out, where
- `special.nctdtridf`: out, where
- `special.nctdtrinc`: out, where
- `special.nctdtrit`: out, where
- `special.ndtri_exp`: out, where
- `special.nrdtrimn`: out, where
- `special.nrdtrisd`: out, where
- `special.obl_ang1_cv`: out, where
- `special.obl_rad1_cv`: out, where
- `special.obl_rad2`: out, where
- `special.obl_rad2_cv`: out, where
- `special.pdtrik`: out, where
- `special.pro_ang1_cv`: out, where
- `special.pro_rad1_cv`: out, where
- `special.pro_rad2`: out, where
- `special.pro_rad2_cv`: out, where
- `special.roots_chebyc`: mu
- `special.roots_chebys`: mu
- `special.roots_sh_chebyt`: mu
- `special.roots_sh_chebyu`: mu
- `special.roots_sh_jacobi`: mu
- `special.roots_sh_legendre`: mu
- `special.stdtridf`: out, where
- `special.tklmbda`: out, where
- `special.wright_bessel`: out, where

### functions/special_orthogonal

- `special.eval_chebyc`: out, where
- `special.eval_chebys`: out, where
- `special.eval_chebyt`: out, where
- `special.eval_chebyu`: out, where
- `special.eval_gegenbauer`: out, where
- `special.eval_genlaguerre`: out, where
- `special.eval_hermite`: out, where
- `special.eval_hermitenorm`: out, where
- `special.eval_jacobi`: out, where
- `special.eval_laguerre`: out, where
- `special.eval_legendre`: out, where
- `special.eval_sh_chebyt`: out, where
- `special.eval_sh_chebyu`: out, where
- `special.eval_sh_jacobi`: out, where
- `special.eval_sh_legendre`: out, where
- `special.roots_chebyt`: mu
- `special.roots_chebyu`: mu
- `special.roots_genlaguerre`: mu
- `special.roots_hermitenorm`: mu
- `special.roots_laguerre`: mu

### functions/special_orthopoly

- `special.chebyc`: monic
- `special.chebys`: monic
- `special.chebyt`: monic
- `special.chebyu`: monic
- `special.genlaguerre`: monic
- `special.hermite`: monic
- `special.hermitenorm`: monic
- `special.laguerre`: monic
- `special.sh_chebyt`: monic
- `special.sh_chebyu`: monic
- `special.sh_jacobi`: monic
- `special.sh_legendre`: monic

### functions/special_tails

- `special.betainc`: out, where
- `special.betaincc`: out, where
- `special.betainccinv`: out, where
- `special.betaincinv`: out, where
- `special.chdtr`: out, where
- `special.chdtrc`: out, where
- `special.chdtri`: out, where
- `special.fdtr`: out, where
- `special.fdtrc`: out, where
- `special.fdtri`: out, where
- `special.gammainc`: out, where
- `special.gammainccinv`: out, where
- `special.gammaincinv`: out, where
- `special.gdtr`: out, where
- `special.gdtrc`: out, where
- `special.stdtr`: out, where
- `special.stdtrit`: out, where

### functions/special_wave

- `special.mathieu_a`: out, where
- `special.mathieu_b`: out, where
- `special.mathieu_cem`: out, where
- `special.mathieu_sem`: out, where
- `special.obl_ang1`: out, where
- `special.obl_cv`: out, where
- `special.obl_rad1`: out, where
- `special.pbdv`: out, where
- `special.pbvv`: out, where
- `special.pbwa`: out, where
- `special.pro_ang1`: out, where
- `special.pro_cv`: out, where
- `special.pro_rad1`: out, where

### functions/stats_continuous

- `stats.studentized_range.stats`: moments (default)
- `stats.uniform.rvs`: size

### functions/stats_fit

- `stats.uniform.fit`: censored
- `stats.weibull_min.fit`: c

### functions/stats_nulls

- `stats.monte_carlo_test`: vectorized, batch, axis, args2 (refused)

### functions/stats_resampling

- `stats.bootstrap`: vectorized, random_state
- `stats.permutation_test`: vectorized, random_state, r_first

### functions/survival

- `concordance_index`: event_observed
- `concordance_index_censored`: tied_tol
- `concordance_index_ipcw`: tied_tol
- `cumulative_dynamic_auc`: tied_tol
- `logrank_test`: t_0, event_observed_A, event_observed_B
- `multivariate_logrank_test`: t_0

### functions/svm

- `svm.l1_min_c`: intercept_scaling

### functions/tree

- `tree.export_graphviz`: out_file, max_depth, feature_names, leaves_parallel, impurity, proportion, rotate, rounded, special_characters, precision, fontname
- `tree.export_text`: feature_names, class_names, max_depth, spacing, decimals

### functions/tsa

- `kpss_test`: pval_threshold
- `select_d`: pval_threshold

### functions/utils

- `utils.compute_sample_weight`: indices
- `utils.gen_even_slices`: n_samples
- `utils.shuffle`: n_samples

### functions/utils_extmath

- `utils.extmath.svd_flip`: u_based_decision
- `utils.extmath.weighted_mode`: axis

### functions/utils_graph

- `utils.graph.single_source_shortest_path_length`: cutoff

### functions/utils_murmurhash

- `utils.murmurhash3_32`: positive

### functions/utils_sparsefuncs

- `utils.sparsefuncs.mean_variance_axis`: return_sum_weights
- `utils.sparsefuncs.min_max_axis`: ignore_nan

### functions/verify_commands

- `verification.causal_lm`: device, formats, output, compare_left, compare_right
- `verification.challenge`: doc, challenge_from_a, challenge_from_b
- `verification.check_fixture`: expect, as_json
- `verification.compare`: commitment_b, challenge_commitment_a, challenge_commitment_b, as_json
- `verification.cross_check`: as_json
- `verification.distributed_program`: compare, output
- `verification.generation`: device, out (refused), expect
- `verification.graph`: expect, out, as_json
- `verification.identity`: lanes, keep, repeats, as_json
- `verification.install_reference`: produced (refused), confirmed (refused), out (refused)
- `verification.lanes`: profile, quick, repeats, tamper, smoke, out, as_json, units, slowest
- `verification.partitioned_program`: compare, output
- `verification.report`: as_json
- `verification.show_paths`: lanes, out, as_json
- `verification.tamper_test`: lanes, as_json

### gbdt

- `ExperimentalTwoLevelFeatureFreq.predict_proba`: X (refused)
- `GradientBoosting`: best_model_min_trees, border_build_max_samples (refused), fold_len_multiplier (refused), fold_permutation_block (refused)
- `GradientBoosting.from_text`: n_classes, numeric_mode, estimator, category_map
- `GradientBoostingClassifier`: criterion, min_weight_fraction_leaf, max_features, verbose, max_leaf_nodes, devices
- `GradientBoostingClassifier.fit`: eval_set (refused)
- `GradientBoostingRegressor`: criterion
- `GradientBoostingRegressor.fit`: eval_set
- `HistGradientBoostingClassifier`: loss, max_features, max_bins, tol, verbose
- `HistGradientBoostingClassifier.score`: sample_weight
- `HistGradientBoostingRegressor`: max_bins (refused), tol, verbose
- `HistGradientBoostingRegressor.score`: sample_weight
- `OrderedRMSE`: border_count
- `OrderedRMSE.predict_proba`: X (refused)

### geostat

- `OrdinaryKriging`: weight, verbose, exact_values
- `OrdinaryKriging.execute`: backend
- `OrdinaryKriging3D`: variogram_model (default), nlags, weight, anisotropy_scaling_y, anisotropy_scaling_z, anisotropy_angle_x, anisotropy_angle_y, anisotropy_angle_z, verbose, exact_values
- `OrdinaryKriging3D.execute`: backend, mask
- `SimpleKriging`: nlags, weight, anisotropy_scaling, anisotropy_angle, verbose, enable_statistics, exact_values
- `SimpleKriging.execute`: backend, mask
- `UniversalKriging`: nlags, weight, anisotropy_scaling, anisotropy_angle, specified_drift, verbose, exact_values
- `UniversalKriging.execute`: backend, specified_drift_arrays, mask
- `VariogramModel.fit`: sample_weight (refused)

### gp

- `GaussianProcessRegressor`: random_state (refused)

### gp_kernels

- `CompoundKernel.hessian`: X (refused)
- `ConstantKernel.__call__`: eval_gradient
- `ExpSineSquared`: length_scale_bounds
- `Matern`: length_scale_bounds (refused)
- `MinMaxKernel`: variance_bounds (refused)
- `MinMaxKernel.__call__`: eval_gradient
- `PairwiseKernel`: gamma_bounds
- `Product.__call__`: eval_gradient
- `RBF.__call__`: eval_gradient (refused)
- `RationalQuadratic`: length_scale_bounds
- `Sum.__call__`: eval_gradient
- `TanimotoKernel.__call__`: eval_gradient
- `WhiteKernel.__call__`: eval_gradient

### graph

- `Louvain`: threshold (default), seed
- `PageRank`: max_iter (refused), tol (default), weight
- `PhenoGraph`: n_jobs, q_tol, louvain_time_limit, n_iterations

### hdbscan

- `HDBSCAN`: max_cluster_size, alpha, n_jobs, copy

### hierarchy

- `AgglomerativeClustering.fit_predict`: connectivity
- `Birch.get_feature_names_out`: input_features
- `FeatureAgglomeration`: memory, compute_full_tree
- `FeatureAgglomeration.fit_transform`: connectivity
- `FeatureAgglomeration.get_feature_names_out`: input_features

### isolation_forest

- `IsolationForest.fit`: sample_weight

### kernel_approx

- `Nystroem`: n_jobs
- `Nystroem.get_feature_names_out`: input_features
- `RBFSampler.get_feature_names_out`: input_features

### kernel_ridge

- `KernelRidge`: degree (refused), coef0 (default)
- `KernelRidge.score`: sample_weight

### kernel_svm

- `NuSVC`: degree, gamma, coef0, shrinking, tol, cache_size, verbose, max_iter, decision_function_shape, break_ties, random_state, nochange_steps, devices
- `NuSVC.score`: sample_weight
- `NuSVR`: C (default), degree, gamma, coef0, shrinking, tol, cache_size, verbose, max_iter, nochange_steps, devices
- `NuSVR.score`: sample_weight
- `SVC`: shrinking, tol, cache_size, nochange_steps
- `SVR`: tol, shrinking, cache_size, verbose, nochange_steps, devices
- `SVR.score`: sample_weight

### kmeans

- `KMeans`: verbose, copy_x, algorithm
- `KMeans.fit_predict`: sample_weight
- `KMeans.fit_transform`: sample_weight
- `KMeans.get_feature_names_out`: input_features

### linear

- `LinearRegression`: copy_X, n_jobs
- `Ridge`: copy_X
- `Ridge.score`: sample_weight

### linear_svm

- `LinearSVC`: penalty, dual, verbose, random_state, linesearch_max_iter, lbfgs_memory (refused)
- `LinearSVR`: C (refused), dual, verbose, linesearch_max_iter, lbfgs_memory (refused)
- `LinearSVR.score`: sample_weight

### lm_byte

- `LanguageModelConfig`: chunked_lm_head_v2 (default)
- `LanguageModelTrainer`: betas, eps
- `LanguageModelTrainer.export_gradients`: named
- `LanguageModelTrainer.fold_export`: into
- `LanguageModelTrainer.for_inference`: threaded (default)
- `LanguageModelTrainer.for_inference_from_checkpoint`: threaded, threads
- `LanguageModelTrainer.from_checkpoint_binary`: resident, logical_shards
- `LanguageModelTrainer.from_checkpoint_bytes`: resident, logical_shards
- `LanguageModelTrainer.load`: resident
- `LanguageModelTrainer.logits`: lengths
- `LanguageModelTrainer.next_bytes`: lengths

### lm_causal

- `CausalLM`: weights, weight_format, max_positions, numeric_profile
- `CausalLM.check`: method
- `CausalLM.generate`: pad_token_id, resident, return_dict_in_generate, min_length, early_stopping
- `CausalLM.generate_text`: do_sample, seed, temperature, top_k, top_p, eos_token_id, pad_token_id, repetition_penalty, no_repeat_ngram_size, min_length, min_new_tokens, bad_words_ids, forced_bos_token_id, forced_eos_token_id, typical_p, epsilon_cutoff, eta_cutoff, num_beams, length_penalty, early_stopping, min_p, top_h
- `CausalLM.load`: weight_format, max_positions, numeric_profile
- `CausalLM.resume_generation`: tokenizer
- `CausalLM.stream`: do_sample, seed, temperature, top_k, top_p, eos_token_id, pad_token_id, repetition_penalty, no_repeat_ngram_size, min_length, min_new_tokens, bad_words_ids, forced_bos_token_id, forced_eos_token_id, typical_p, epsilon_cutoff, eta_cutoff, num_beams, min_p, top_h
- `CausalLM.stream_text`: do_sample, seed, temperature, top_k, top_p, eos_token_id, pad_token_id, repetition_penalty, no_repeat_ngram_size, min_length, min_new_tokens, bad_words_ids, forced_bos_token_id, forced_eos_token_id, typical_p, epsilon_cutoff, eta_cutoff, num_beams, min_p, top_h
- `CausalLMState`: layers
- `CausalLMState.load_layers`: layers
- `CausalLMState.set_layer_state`: cached_tokens
- `Checkpoint`: files, weight_map, root
- `Checkpoint.read`: bf16
- `ModelPlan`: n_heads, n_kv_heads, head_dim, intermediate, tie_embeddings, max_position_embeddings, block_options, block_kwargs, config, family
- `SafetensorsFile.read`: bf16
- `TensorInfo`: name (refused), dtype (refused), shape (refused), begin (refused), end (refused), file (refused)
- `Tokenizer`: added, normalizer, bos_ids, eos_ids, ignore_merges, source
- `Tokenizer.decode`: errors
- `Tokenizer.decode_batch`: skip_special_tokens, errors
- `Tokenizer.encode`: add_special_tokens, split_special_tokens, data
- `Tokenizer.encode_batch`: add_special_tokens, split_special_tokens
- `Tokenizer.encode_bytes`: text, split_special_tokens (default)
- `Tokenizer.pretokenize`: text

### lm_tokenizer

- `BpeTokenizer.decode_batch`: errors
- `BpeTokenizer.encode_batch`: allowed_special, disallowed_special
- `BpeTokenizer.encode_bytes`: allowed_special, disallowed_special
- `BpeVocabularyTrainer`: backend (refused)
- `TokenBatches`: tokens_dir, batch, length
- `TokenBatches.prefetch`: depth
- `TokenizedCorpus`: tokens_dir, vocabulary_path

### logistic

- `LogisticRegression`: verbose, n_jobs, linesearch_max_iter
- `QNRegressor`: l1_strength (refused), tol, delta, linesearch_max_iter, lbfgs_memory (refused), penalty_normalized
- `QNRegressor.fit`: sample_weight
- `QNRegressor.score`: sample_weight

### manifold

- `UMAP`: min_dist (refused), spread (refused), low_memory, n_jobs, set_op_mix_ratio, repulsion_strength, target_metric_kwds, verbose, tqdm_kwds
- `UMAP.get_feature_names_out`: input_features

### meta_more

- `ClassifierChain`: order, random_state, verbose
- `FixedThresholdClassifier`: pos_label
- `FixedThresholdClassifier.score`: sample_weight
- `FrozenEstimator.score`: sample_weight
- `OneVsOneClassifier`: n_jobs
- `OneVsOneClassifier.score`: sample_weight
- `OutputCodeClassifier`: n_jobs
- `OutputCodeClassifier.score`: sample_weight
- `RegressorChain`: verbose
- `RegressorChain.score`: sample_weight
- `SelfTrainingClassifier`: verbose
- `SelfTrainingClassifier.score`: sample_weight
- `TunedThresholdClassifierCV`: response_method, n_jobs, random_state
- `TunedThresholdClassifierCV.score`: sample_weight

### mixedmodels

- `Autoregressive`: grid (refused)
- `Binomial`: link (refused)
- `GEE`: offset
- `GEE.fit`: scaling_factor
- `Gaussian`: link
- `MixedGLM.fit`: method, xatol, fatol
- `MixedGLM.predict`: exog, offset, exposure
- `MixedLM`: use_sqrt
- `MixedLM.fit`: niter_sa, full_output, xatol, fatol
- `Poisson`: link

### mixture

- `GaussianMixture`: tol, verbose, verbose_interval

### mlp

- `MLPClassifier`: power_t, verbose, beta_1, beta_2, epsilon, max_fun
- `MLPClassifier.partial_fit`: sample_weight
- `MLPRegressor.score`: sample_weight

### multitask

- `MultiTaskElasticNet`: copy_X
- `MultiTaskElasticNet.fit`: sample_weight
- `MultiTaskElasticNet.score`: sample_weight
- `MultiTaskElasticNetCV`: fit_intercept, max_iter (default), tol, copy_X, verbose, n_jobs
- `MultiTaskElasticNetCV.fit`: sample_weight
- `MultiTaskElasticNetCV.score`: sample_weight
- `MultiTaskLasso`: copy_X
- `MultiTaskLasso.score`: sample_weight
- `MultiTaskLassoCV`: eps (default), tol, copy_X, verbose, n_jobs
- `MultiTaskLassoCV.fit`: sample_weight
- `MultiTaskLassoCV.score`: sample_weight

### naive_bayes

- `BernoulliNB`: force_alpha, fit_prior, class_prior
- `BernoulliNB.fit`: sample_weight
- `BernoulliNB.partial_fit`: sample_weight
- `CategoricalNB`: force_alpha, fit_prior, class_prior
- `CategoricalNB.partial_fit`: sample_weight
- `ComplementNB`: force_alpha, fit_prior, class_prior
- `ComplementNB.fit`: sample_weight
- `ComplementNB.partial_fit`: sample_weight
- `MultinomialNB`: fit_prior, class_prior
- `MultinomialNB.fit`: sample_weight
- `MultinomialNB.partial_fit`: sample_weight

### neighbors

- `KNeighborsClassifier`: n_jobs, query_tile
- `KNeighborsClassifier.kneighbors`: n_neighbors
- `KNeighborsClassifier.kneighbors_graph`: n_neighbors
- `KNeighborsRegressor`: p (default), n_jobs, query_tile
- `KNeighborsRegressor.kneighbors`: n_neighbors
- `KNeighborsRegressor.kneighbors_graph`: n_neighbors
- `KNeighborsRegressor.score`: sample_weight
- `KNeighborsTransformer`: metric, p, metric_params, n_jobs, query_tile
- `KNeighborsTransformer.get_feature_names_out`: input_features
- `KNeighborsTransformer.kneighbors`: n_neighbors, return_distance (default)
- `KNeighborsTransformer.kneighbors_graph`: n_neighbors, mode
- `NearestNeighbors`: n_jobs, query_tile
- `NearestNeighbors.kneighbors_graph`: n_neighbors
- `NearestNeighbors.radius_neighbors_graph`: radius
- `RadiusNeighborsClassifier`: n_jobs
- `RadiusNeighborsClassifier.radius_neighbors`: radius
- `RadiusNeighborsClassifier.radius_neighbors_graph`: radius
- `RadiusNeighborsClassifier.score`: sample_weight
- `RadiusNeighborsRegressor`: n_jobs
- `RadiusNeighborsRegressor.radius_neighbors`: radius
- `RadiusNeighborsRegressor.radius_neighbors_graph`: radius
- `RadiusNeighborsRegressor.score`: sample_weight
- `RadiusNeighborsTransformer`: algorithm, leaf_size, p, metric_params, n_jobs, query_tile
- `RadiusNeighborsTransformer.get_feature_names_out`: input_features
- `RadiusNeighborsTransformer.radius_neighbors`: radius, return_distance (default)
- `RadiusNeighborsTransformer.radius_neighbors_graph`: radius

### nlme

- `NonlinearMixedEffects`: eta_model, covariates (refused), tol, max_inner_iter, exploratory_alpha, smoothing_alpha, simulated_annealing, annealing_factor, n_kernel_iter, target_acceptance, rw_step, rw_init, optimization_tol, is_df, seed, theta_bounds, covariate_bounds, covariate_fixed, sigma_fixed
- `NonlinearMixedEffects.fit`: MDV
- `NonlinearMixedEffects.from_nmtran`: method, max_iter, tol, max_inner_iter, covariance, covariance_matrix, n_burn, n_exploratory, n_smoothing, exploratory_alpha, smoothing_alpha, simulated_annealing, n_annealing, annealing_factor, n_chains, n_kernel_iter, target_acceptance, rw_step, rw_init, optimization_iter, optimization_tol, n_fim_iter, n_is_samples, is_df, seed
- `NonlinearMixedEffects.predict`: EVID, MDV, RATE, CMT, SS, II, ADDL, COV
- `NonlinearMixedEffects.simulate`: EVID, MDV, RATE, CMT, SS, II, ADDL, COV

### nn_blocks

- `Mamba1Block`: weights
- `Mamba1Block.forward`: lengths
- `Mamba1Block.load_state_dict`: strict (refused)
- `Mamba1Block.to`: dtype, non_blocking, copy
- `Mamba1State`: profile_id, absolute_position
- `Mamba2Block`: weights
- `Mamba2Block.forward`: lengths
- `Mamba2Block.load_state_dict`: strict
- `Mamba2Block.to`: dtype, non_blocking, copy
- `Mamba2State`: buffered_tokens
- `Mamba3Block`: weights
- `Mamba3Block.forward`: lengths
- `Mamba3Block.load_state_dict`: strict
- `Mamba3Block.to`: dtype, non_blocking, copy
- `Mamba3State`: buffered_tokens, pending
- `TransformerBlock`: weights, n_kv_heads, head_dim, max_positions
- `TransformerBlock.load_state_dict`: strict
- `TransformerBlock.to`: dtype, non_blocking, copy

### nn_cnn_layers

- `AdaptiveAvgPool2d.fit`: y
- `AdaptiveMaxPool2d.fit`: y
- `AvgPool1d`: ceil_mode
- `AvgPool1d.fit`: y
- `AvgPool2d.fit`: y
- `BasicBlock`: downsample, input_shape
- `BasicBlock.fit`: y
- `BasicBlock.train`: mode
- `BatchNorm1d`: affine, track_running_stats, input_shape
- `BatchNorm1d.fit`: y
- `BatchNorm1d.train`: mode
- `BatchNorm2d`: affine, input_shape (refused)
- `BatchNorm2d.fit`: y
- `BatchNorm2d.train`: mode
- `Conv1d`: groups, padding_mode
- `Conv1d.backward`: x
- `Conv1d.backward_tensor`: x
- `Conv1d.fit`: y
- `Conv2d`: bias
- `Conv2d.backward`: x
- `Conv2d.backward_tensor`: x
- `Conv2d.fit`: y
- `Dropout2d.fit`: y
- `Dropout2d.train`: mode
- `MaxPool1d`: dilation, ceil_mode
- `MaxPool1d.fit`: y
- `MaxPool2d.fit`: y

### nn_generator

- `Generator.dropout`: offset
- `Generator.uniform`: low, high

### nn_graph_layers

- `Embedding.backward`: grad
- `Embedding.from_pretrained`: max_norm, norm_type, scale_grad_by_freq, sparse
- `GCNConv`: bias
- `MoEBlock.backward_tensor`: dy

### nn_layers

- `AFNO2D`: hidden_size_factor
- `Conv3d`: stride, dilation, groups, padding_mode (refused)
- `ConvTranspose2d`: padding, output_padding, groups, bias, dilation, padding_mode
- `ConvTranspose3d`: padding, bias, dilation, padding_mode
- `LayerNorm`: elementwise_affine, bias
- `LayerNorm.backward_tensor`: dy
- `Upsample`: size, align_corners, recompute_scale_factor

### nn_optim

- `Adadelta`: params, groups
- `Adadelta.bind_params`: groups
- `Adadelta.join`: connect_timeout, timeout
- `Adadelta.step_all_reduce`: world_size
- `Adadelta.zero_grad`: set_to_none
- `Adafactor`: params, groups
- `Adafactor.bind_params`: groups
- `Adafactor.join`: connect_timeout, timeout
- `Adafactor.step_all_reduce`: world_size
- `Adafactor.zero_grad`: set_to_none
- `Adagrad`: params, groups
- `Adagrad.bind_params`: groups
- `Adagrad.join`: connect_timeout, timeout
- `Adagrad.step_all_reduce`: world_size
- `Adagrad.zero_grad`: set_to_none
- `Adam`: params, resident, groups
- `Adam.bind_params`: groups
- `Adam.join`: connect_timeout, timeout
- `Adam.step_accumulated`: max_norm
- `Adam.step_all_reduce`: max_norm, world_size
- `Adam.zero_grad`: set_to_none
- `AdamW`: params
- `AdamW.join`: connect_timeout, timeout
- `AdamW.step_accumulated`: max_norm
- `AdamW.step_all_reduce`: max_norm, world_size
- `AdamW.zero_grad`: set_to_none
- `Adamax`: params, groups
- `Adamax.bind_params`: groups
- `Adamax.join`: connect_timeout, timeout
- `Adamax.step_all_reduce`: world_size
- `Adamax.zero_grad`: set_to_none
- `GradScaler.step`: max_norm
- `LAMB`: params, grad_averaging
- `LAMB.bind_params`: groups
- `LAMB.join`: connect_timeout, timeout
- `LAMB.step_all_reduce`: world_size
- `LAMB.zero_grad`: set_to_none
- `Lion`: params
- `Lion.join`: connect_timeout, timeout
- `Lion.step_all_reduce`: world_size
- `Lion.zero_grad`: set_to_none
- `NAdam`: params, groups
- `NAdam.bind_params`: groups
- `NAdam.join`: connect_timeout, timeout
- `NAdam.step_all_reduce`: world_size
- `NAdam.zero_grad`: set_to_none
- `ParamGroup`: dampening, nesterov, betas, eps, centered, lr_decay, initial_accumulator_value, momentum_decay, decoupled_weight_decay, d, rho
- `RAdam`: params, maximize, groups
- `RAdam.bind_params`: groups
- `RAdam.join`: connect_timeout, timeout
- `RAdam.step_all_reduce`: world_size
- `RAdam.zero_grad`: set_to_none
- `RMSprop`: params
- `RMSprop.bind_params`: groups
- `RMSprop.join`: connect_timeout, timeout
- `RMSprop.step_all_reduce`: world_size
- `RMSprop.zero_grad`: set_to_none
- `SGD`: params, resident
- `SGD.join`: connect_timeout, timeout
- `SGD.step_accumulated`: max_norm
- `SGD.step_all_reduce`: max_norm
- `SGD.zero_grad`: set_to_none

### nn_schedule

- `ChainedScheduler`: optimizer
- `ConstantLR`: last_epoch
- `ConstantLR.step`: epoch
- `ConstantWithWarmupLR`: last_epoch
- `ConstantWithWarmupLR.step`: epoch
- `CosineAnnealingLR`: eta_min (default), last_epoch
- `CosineAnnealingLR.step`: epoch
- `CosineAnnealingWarmRestarts`: last_epoch
- `CosineAnnealingWarmRestarts.step`: epoch
- `CyclicLR`: last_epoch
- `CyclicLR.step`: epoch
- `ExponentialLR`: last_epoch
- `ExponentialLR.step`: epoch
- `LambdaLR`: optimizer (refused), last_epoch
- `LinearLR`: end_factor (default), last_epoch
- `LinearLR.step`: epoch
- `MultiStepLR`: last_epoch
- `MultiStepLR.step`: epoch
- `MultiplicativeLR`: optimizer (refused), last_epoch
- `OneCycleLR`: epochs, steps_per_epoch, last_epoch
- `PolynomialLR`: last_epoch
- `PolynomialLR.step`: epoch
- `ReduceLROnPlateau`: min_lr, eps
- `ReduceLROnPlateau.step`: epoch
- `SequentialLR`: last_epoch
- `StepLR`: last_epoch
- `StepLR.step`: epoch
- `WarmupCosineLR`: last_epoch
- `WarmupCosineLR.step`: epoch
- `WarmupLinearLR`: last_epoch
- `WarmupLinearLR.step`: epoch

### nn_scvi

- `SCVI`: n_layers (default), encode_covariates, deeply_inject_covariates, validation_size, shuffle_set_split, early_stopping_patience, early_stopping_min_delta, check_val_every_n_epoch, eps, n_steps_kl_warmup, max_kl_weight, min_kl_weight
- `SCVI.fit`: batch
- `SCVI.fit_transform`: batch, labels
- `SCVI.get_elbo`: indices, batch_size, dataloader, batch, labels
- `SCVI.get_latent_representation`: indices (refused), give_mean, mc_samples, batch_size, return_dist, dataloader, batch
- `SCVI.get_marginal_ll`: indices, batch_size, n_mc_samples_per_pass, dataloader, batch, labels
- `SCVI.get_normalized_expression`: indices, transform_batch, n_samples, n_samples_overall, weights, batch_size, return_mean, return_numpy, silent, dataloader, batch, gene_list
- `SCVI.get_reconstruction_error`: indices, batch_size, dataloader, batch, labels
- `SCVI.load`: prefix
- `SCVI.posterior_predictive_sample`: indices, n_samples, batch_size, dataloader, batch, labels, gene_list
- `SCVI.save`: prefix, save_anndata
- `SCVI.set_state`: init_params, validation_curve

### nn_sequential

- `LanguageModel`: eps, weight_decay
- `Sequential.afno2d`: hard_thresholding_fraction
- `Sequential.attention`: theta, window, causal
- `Sequential.avg_pool1d`: stride, padding
- `Sequential.avg_pool3d`: divisor_override
- `Sequential.backward`: of
- `Sequential.batch_norm1d`: momentum, affine, track_running_stats
- `Sequential.batch_norm2d`: momentum, affine, track_running_stats
- `Sequential.batch_norm3d`: momentum, affine, track_running_stats
- `Sequential.check`: method
- `Sequential.concat`: axis
- `Sequential.configure`: tol, n_iter_no_change
- `Sequential.conv1d`: stride, padding_mode
- `Sequential.conv2d`: groups, padding_mode
- `Sequential.conv3d`: stride, dilation, bias
- `Sequential.conv_transpose1d`: output_padding, bias, dilation
- `Sequential.conv_transpose2d`: groups, bias, dilation
- `Sequential.conv_transpose3d`: output_padding, groups, bias, dilation
- `Sequential.evaluate`: lengths
- `Sequential.fit`: restore_best_weights, steps, graph_weight
- `Sequential.forward`: lengths
- `Sequential.gat_conv`: concat, negative_slope, add_self_loops
- `Sequential.gcn_conv`: improved, add_self_loops (refused), bias
- `Sequential.gin_conv`: eps
- `Sequential.glu`: dim
- `Sequential.gru`: bias
- `Sequential.instance_norm1d`: momentum
- `Sequential.instance_norm2d`: momentum, track_running_stats
- `Sequential.instance_norm3d`: momentum
- `Sequential.load_state_dict`: assign (refused), source, names, prefix
- `Sequential.loss_and_grads`: lengths, target_lengths
- `Sequential.lstm`: num_layers, bias, dropout, output
- `Sequential.max_pool3d`: stride, dilation, return_indices
- `Sequential.moe`: norm_topk_prob
- `Sequential.multihead_attention`: dropout, add_bias_kv, add_zero_attn, attn_mask, key_padding_mask
- `Sequential.named_parameters`: recurse, remove_duplicate
- `Sequential.parameters`: recurse
- `Sequential.positional_encoding`: max_len
- `Sequential.predict`: dtype, graph_weight
- `Sequential.predict_proba`: dtype, lengths, graph, graph_weight
- `Sequential.prelu`: init
- `Sequential.rnn`: num_layers, nonlinearity, bias, dropout, bidirectional, output
- `Sequential.rotary`: theta
- `Sequential.sage_conv`: bias
- `Sequential.sliding_window_inference`: roi_size, sigma_scale, cval, progress, with_coord, buffer_dim, roi_weight_map
- `Sequential.sparsemax`: dim (default)
- `Sequential.to`: device, non_blocking, copy
- `Sequential.train_steps`: lengths, target_lengths
- `Sequential.transformer_block`: window, rope_theta, rope_dim, rope_scaling, qkv_bias, o_bias, norm, norm_eps, norm_bias, mlp, mlp_bias, qk_norm, attn_softcap
- `Sequential.transformer_decoder_layer`: activation, bias, tgt_key_padding_mask, memory_key_padding_mask
- `Sequential.transformer_encoder_layer`: bias, key_padding_mask

### nn_session

- `DistributedProgram.fit`: huber_delta
- `DistributedProgram.join`: connect_timeout, timeout
- `ImportedProgram.decode`: state, unroll, iteration
- `ImportedProgram.distribute`: devices (default), logical_shards (default), parameters, seed
- `ImportedProgram.fit`: parameters, loss (default), seed, huber_delta, tol, n_iter_no_change, source, steps, schedule, validation, validation_program, check_val_every_n_epoch, checkpoint_every, checkpoint_path, grad_scaler, recompute_every
- `ImportedProgram.fit_if`: parameters, loss (default), seed, huber_delta, tol, n_iter_no_change
- `ImportedProgram.inspect`: optimize, explain
- `ImportedProgram.partition`: devices (default), tensor_shards (default), microbatches (default), parameters, seed
- `ImportedProgram.profile`: dynamic_shapes, optimize
- `ImportedProgram.run`: stream (refused)
- `ImportedProgram.run_dynamic`: optimize, profile
- `ImportedProgram.run_if`: optimize
- `ImportedProgram.run_torch`: stream
- `ImportedProgram.save`: verify
- `ImportedProgram.save_control`: otherwise, optimizer, seed
- `ImportedProgram.save_training`: source
- `ImportedProgram.validate`: device, mode, training
- `ImportedProgram.vjp_if`: parameters
- `ImportedProgram.vjp_while`: parameters
- `ImportedProgram.while_loop`: optimize, check_every, iteration
- `PartitionedProgram.fit`: loss (default), huber_delta
- `Program.decode`: state, unroll, iteration
- `Program.distribute`: devices (default), parameters
- `Program.fit`: seed (default), huber_delta, schedule, validation_program, check_val_every_n_epoch
- `Program.fit_if`: parameters, loss (default), huber_delta, tol, n_iter_no_change
- `Program.jvp`: argnums
- `Program.partition`: devices (default), parameters
- `Program.profile`: dynamic_shapes
- `Program.run`: stream
- `Program.run_dynamic`: profile
- `Program.run_if`: optimize
- `Program.vjp`: argnums
- `Program.vmap_report`: out_axes
- `Program.while_loop`: optimize (default), check_every, iteration
- `Session.adaptive_max_pool1d`: return_indices
- `Session.adaptive_max_pool2d`: return_indices
- `Session.afno2d`: hard_thresholding_fraction
- `Session.all`: keepdim, keepdims
- `Session.any`: keepdim, keepdims
- `Session.arange`: stop, step
- `Session.argmax`: keepdims
- `Session.argmin`: keepdim, int32, axis, keepdims
- `Session.argsort`: dim, descending, axis
- `Session.attention`: dropout_p (refused), scale
- `Session.attention_block`: batch_size, n_kv_heads, window, requires_grad, rope_theta, rope_scaling, rope_dim, qkv_bias, o_bias, norm, norm_eps, norm_bias, mlp, mlp_bias, qk_norm, attn_softcap
- `Session.avg_pool3d`: ceil_mode, divisor_override
- `Session.batch_norm`: eps
- `Session.binary_cross_entropy_with_logits`: reduction
- `Session.conv2d`: groups
- `Session.conv_transpose1d`: groups, dilation
- `Session.cross_entropy`: size_average, reduce
- `Session.ctc_loss`: blank, zero_infinity
- `Session.cummax`: reverse, axis
- `Session.cummin`: reverse, axis
- `Session.cumprod`: reverse, axis
- `Session.custom_op`: outputs
- `Session.dmpnn`: ffn, ffn_activation, ffn_dropout, bn_momentum, bn_eps
- `Session.embedding`: norm_type
- `Session.embedding_bag`: max_norm, norm_type, scale_grad_by_freq, sparse (refused)
- `Session.fft`: dim
- `Session.fft2`: s, dim, norm
- `Session.fftn`: s, dim, norm
- `Session.flatten`: start_dim (default), end_dim
- `Session.function`: arrays
- `Session.gelu`: approximate
- `Session.gradient_report`: values
- `Session.group_norm`: eps
- `Session.gru`: reverse, return_state
- `Session.hardsigmoid`: alpha, beta
- `Session.huber_loss`: weight
- `Session.ifft`: n, dim, norm
- `Session.ifft2`: s, dim, norm
- `Session.ifftn`: s, dim, norm
- `Session.instance_norm`: use_input_stats (default), eps
- `Session.interpolate`: recompute_scale_factor
- `Session.irfft`: dim, norm
- `Session.irfft2`: dim, norm
- `Session.irfftn`: s, dim, norm
- `Session.l1_loss`: reduction, weight
- `Session.lm_head_loss`: ignore_index
- `Session.lm_pick`: pad_token_id, do_sample, temperature, top_k, top_p, seed
- `Session.load_distributed`: devices (default)
- `Session.load_partitioned`: devices (default)
- `Session.load_state`: requires_grad (default)
- `Session.load_weights`: path (default)
- `Session.logsumexp`: keepdim
- `Session.lstm`: lengths, reverse
- `Session.mamba_block`: version, batch_size, requires_grad
- `Session.max`: keepdims
- `Session.max_pool1d`: return_indices
- `Session.max_pool3d`: return_indices
- `Session.mean`: keepdims
- `Session.min`: keepdim, axis, keepdims
- `Session.multihead_attention`: key_lengths, dropout_p, training, seed, counter
- `Session.nb_log_prob`: eps
- `Session.nll_loss`: ignore_index
- `Session.non_max_suppression`: center_point_box
- `Session.optimizer`: nesterov, beta1, beta2, alpha, centered, initial_accumulator_value, clip_grad_value
- `Session.param_group_optimizer`: nesterov, beta1, beta2, eps, schedule, step_size, gamma, alpha, centered, lr_decay, initial_accumulator_value, clip_grad_value
- `Session.positional_encoding`: training
- `Session.rfft`: n, dim, norm
- `Session.rfft2`: s, dim, norm
- `Session.rfftn`: s, dim, norm
- `Session.rms_norm`: eps
- `Session.rnn`: lengths, return_state
- `Session.rotary`: offset, theta
- `Session.run`: dynamic_shapes, optimize
- `Session.scatter`: reduce
- `Session.smooth_l1_loss`: reduction
- `Session.sort`: dim, descending, axis
- `Session.split`: dim
- `Session.stack`: axis
- `Session.state`: ids
- `Session.std`: correction, keepdim, axis, keepdims
- `Session.sum`: keepdims
- `Session.take`: index_tensor
- `Session.topk`: dim, sorted
- `Session.transpose`: a, b
- `Session.var`: correction, keepdim, axis, keepdims
- `Session.vjp`: create_graph
- `Session.zinb_log_prob`: eps

### omp

- `OrthogonalMatchingPursuit`: precompute
- `OrthogonalMatchingPursuit.score`: sample_weight
- `OrthogonalMatchingPursuitCV`: copy, n_jobs, verbose
- `OrthogonalMatchingPursuitCV.score`: sample_weight

### optimize_objective

- `Anderson`: w0
- `ExcitingMixing`: alphamax
- `KrylovJacobian`: rdiff, outer_k

### pipeline

- `Pipeline`: memory, verbose
- `Pipeline.fit_predict`: y (refused)
- `Pipeline.get_feature_names_out`: input_features
- `Pipeline.score`: sample_weight
- `make_pipeline`: memory, transform_input, verbose
- `make_union`: n_jobs, verbose

### pls

- `CCA`: scale, tol, copy
- `CCA.get_feature_names_out`: input_features
- `CCA.inverse_transform`: y
- `CCA.predict`: copy
- `CCA.score`: sample_weight
- `CCA.transform`: copy
- `PLSCanonical`: scale, max_iter, tol, copy
- `PLSCanonical.get_feature_names_out`: input_features
- `PLSCanonical.inverse_transform`: y
- `PLSCanonical.predict`: copy
- `PLSCanonical.score`: sample_weight
- `PLSCanonical.transform`: copy
- `PLSRegression`: scale (refused), max_iter (refused), tol (refused), copy
- `PLSRegression.get_feature_names_out`: input_features
- `PLSRegression.predict`: copy
- `PLSRegression.score`: sample_weight
- `PLSRegression.transform`: copy
- `PLSSVD`: copy
- `PLSSVD.get_feature_names_out`: input_features

### prep

- `ArcsinhTransformer.get_feature_names_out`: input_features
- `Binarizer`: copy
- `Binarizer.transform`: copy
- `ClippedStandardScaler`: zero_center
- `ClippedStandardScaler.get_feature_names_out`: input_features
- `FunctionTransformer`: accept_sparse
- `FunctionTransformer.get_feature_names_out`: input_features
- `HighlyVariableGenes`: max_disp
- `HighlyVariableGenes.get_feature_names_out`: input_features
- `KBinsDiscretizer`: subsample, random_state
- `KBinsDiscretizer.fit_transform`: sample_weight
- `KBinsDiscretizer.get_feature_names_out`: input_features
- `LabelBinarizer.inverse_transform`: threshold
- `Log1pTransformer.get_feature_names_out`: input_features
- `MaxAbsScaler.get_feature_names_out`: input_features
- `MissingIndicator`: error_on_new
- `MissingIndicator.get_feature_names_out`: input_features
- `Normalizer`: copy
- `Normalizer.get_feature_names_out`: input_features
- `Normalizer.transform`: copy
- `OneHotEncoder`: categories, max_categories
- `OneHotEncoder.get_feature_names_out`: input_features
- `OrdinalEncoder`: min_frequency
- `OrdinalEncoder.get_feature_names_out`: input_features
- `PolynomialFeatures`: order (refused)
- `PolynomialFeatures.get_feature_names_out`: input_features
- `PowerTransformer`: copy
- `PowerTransformer.get_feature_names_out`: input_features
- `QuantileTransformer`: ignore_implicit_zeros, subsample, copy
- `QuantileTransformer.get_feature_names_out`: input_features
- `RegressOut.get_feature_names_out`: input_features
- `RobustScaler`: with_centering, with_scaling, copy
- `RobustScaler.get_feature_names_out`: input_features
- `Scrublet`: stdev_doublet_rate, gene_mask, log_transform, random_state (refused)
- `SimpleImputer`: fill_value, copy, keep_empty_features
- `SimpleImputer.get_feature_names_out`: input_features
- `SplineTransformer`: order
- `SplineTransformer.fit_transform`: sample_weight
- `SplineTransformer.get_feature_names_out`: input_features
- `TargetEncoder`: categories (default)
- `TargetEncoder.get_feature_names_out`: input_features
- `TotalCountNormalizer`: columns
- `TotalCountNormalizer.get_feature_names_out`: input_features

### randstream

- `LatinHypercube`: seed
- `LatinHypercube.random`: workers
- `MultinomialQMC`: seed (refused)
- `MultivariateNormalQMC`: cov_root, seed
- `PoissonDisk`: seed
- `PoissonDisk.random`: workers
- `RandomStream.choice`: shuffle
- `RandomStream.integers`: dtype, endpoint
- `RandomStream.multivariate_normal`: check_valid (refused), tol (refused)
- `RandomStream.random`: dtype (refused)
- `RandomStream.standard_exponential`: dtype
- `RandomStream.standard_gamma`: dtype
- `RandomStream.standard_normal`: dtype (refused)
- `Sobol.random`: workers (default)

### robust_linear

- `RANSACRegressor`: max_skips, stop_n_inliers, stop_score, stop_probability, loss
- `RANSACRegressor.fit`: sample_weight
- `RANSACRegressor.score`: sample_weight
- `TheilSenRegressor`: fit_intercept, n_subsamples, max_iter (default), tol, n_jobs, verbose
- `TheilSenRegressor.score`: sample_weight

### scaler

- `MinMaxScaler`: copy
- `MinMaxScaler.get_feature_names_out`: input_features
- `StandardScaler.fit_transform`: sample_weight
- `StandardScaler.inverse_transform`: copy
- `StandardScaler.transform`: copy

### scorer

- `make_scorer`: k, numeric_mode

### select

- `GenericUnivariateSelect`: score_func (default)
- `GenericUnivariateSelect.get_feature_names_out`: input_features
- `GenericUnivariateSelect.get_support`: indices
- `SelectFdr`: score_func (default)
- `SelectFdr.get_feature_names_out`: input_features
- `SelectFdr.get_support`: indices
- `SelectFpr.get_feature_names_out`: input_features
- `SelectFpr.get_support`: indices
- `SelectFwe`: score_func (default)
- `SelectFwe.get_feature_names_out`: input_features
- `SelectFwe.get_support`: indices
- `SelectKBest.get_feature_names_out`: input_features
- `SelectKBest.get_support`: indices
- `SelectPercentile`: score_func (default)
- `SelectPercentile.get_feature_names_out`: input_features
- `SelectPercentile.get_support`: indices
- `VarianceThreshold.get_feature_names_out`: input_features

### seqmc

- `BearingsOnly`: dt (default), sensor (default)
- `CategoricalHMM`: n_features, verbose, init_params
- `CategoricalHMM.predict`: lengths
- `CategoricalHMM.score`: lengths
- `GaussianHMM`: min_covar, params, init_params (refused)
- `GaussianHMM.predict`: lengths
- `ParticleFilter`: verbose
- `UserStateSpace`: mu0

### sequence

- `GRUClassifier`: num_layers (refused), nonlinearity, predict_chunk, lr_schedule, bidirectional, dropout, early_stopping, validation_fraction, n_iter_no_change, tol, warm_start
- `GRUClassifier.fit`: restore_best, sample_weight, h_0, c_0
- `GRUClassifier.hidden_sequence`: lengths, c_0
- `GRUClassifier.partial_fit`: source, steps, sample_weight, h_0, c_0, validation_data
- `GRUClassifier.predict`: lengths, h_0, c_0
- `GRUClassifier.predict_proba`: lengths, h_0, c_0
- `GRUClassifier.score`: lengths, sample_weight
- `GRUClassifier.step`: c_0, lengths
- `GRURegressor`: nonlinearity, predict_chunk, lr_schedule, bidirectional, dropout, clip_grad_norm, early_stopping, validation_fraction, n_iter_no_change, tol, warm_start
- `GRURegressor.fit`: restore_best, h_0, c_0, validation_data
- `GRURegressor.hidden_sequence`: lengths, c_0
- `GRURegressor.partial_fit`: source, steps, sample_weight, c_0, validation_data
- `GRURegressor.predict`: lengths, h_0, c_0
- `GRURegressor.score`: lengths, sample_weight
- `GRURegressor.step`: c_0, lengths
- `LSTMClassifier`: num_layers, nonlinearity, predict_chunk, lr_schedule, bidirectional, dropout, clip_grad_norm, early_stopping, validation_fraction, n_iter_no_change, tol, warm_start
- `LSTMClassifier.fit`: restore_best, source, sample_weight, lengths, h_0, c_0, validation_data
- `LSTMClassifier.hidden_sequence`: lengths
- `LSTMClassifier.partial_fit`: source (refused), steps, sample_weight, h_0, c_0, validation_data
- `LSTMClassifier.predict`: lengths, h_0, c_0
- `LSTMClassifier.predict_proba`: lengths, h_0, c_0
- `LSTMClassifier.score`: lengths
- `LSTMClassifier.step`: lengths
- `LSTMRegressor`: nonlinearity, predict_chunk, clip_grad_norm, validation_fraction, tol, warm_start
- `LSTMRegressor.fit`: restore_best, source, validation_data
- `LSTMRegressor.partial_fit`: source, steps, sample_weight, validation_data
- `LSTMRegressor.step`: lengths
- `RNNClassifier`: num_layers, predict_chunk, lr_schedule, output (refused), bidirectional, dropout, clip_grad_norm, class_weight, early_stopping, validation_fraction, n_iter_no_change, tol, warm_start
- `RNNClassifier.fit`: restore_best, source, sample_weight, h_0, c_0, validation_data
- `RNNClassifier.hidden_sequence`: lengths, c_0
- `RNNClassifier.partial_fit`: source, steps, sample_weight, h_0, c_0, validation_data
- `RNNClassifier.predict`: lengths, h_0, c_0
- `RNNClassifier.predict_proba`: h_0, c_0
- `RNNClassifier.step`: c_0, lengths
- `RNNRegressor`: nonlinearity, predict_chunk, lr_schedule, bidirectional, dropout, clip_grad_norm, early_stopping, validation_fraction, n_iter_no_change, tol, warm_start
- `RNNRegressor.fit`: restore_best, source, sample_weight, c_0, validation_data
- `RNNRegressor.hidden_sequence`: c_0
- `RNNRegressor.partial_fit`: steps, sample_weight, h_0, c_0
- `RNNRegressor.predict`: c_0
- `RNNRegressor.step`: c_0, lengths

### sgd

- `PassiveAggressiveClassifier`: fit_intercept, verbose, n_jobs, class_weight, store_history
- `PassiveAggressiveClassifier.fit`: coef_init, intercept_init
- `PassiveAggressiveClassifier.score`: sample_weight
- `PassiveAggressiveRegressor`: fit_intercept, verbose, loss (default), store_history
- `PassiveAggressiveRegressor.fit`: coef_init, intercept_init
- `Perceptron`: penalty, alpha, l1_ratio, fit_intercept, verbose, eta0, n_jobs, class_weight, store_history
- `Perceptron.fit`: sample_weight, coef_init
- `Perceptron.partial_fit`: sample_weight
- `Perceptron.score`: sample_weight
- `SGDClassifier`: l1_ratio, fit_intercept, verbose, epsilon, n_jobs, power_t, average
- `SGDClassifier.fit`: coef_init
- `SGDClassifier.partial_fit`: sample_weight
- `SGDOneClassSVM`: fit_intercept, verbose, power_t, store_history
- `SGDOneClassSVM.fit`: sample_weight, coef_init, offset_init
- `SGDOneClassSVM.partial_fit`: sample_weight
- `SGDRegressor`: l1_ratio, verbose, epsilon, power_t
- `SGDRegressor.fit`: intercept_init
- `SGDRegressor.partial_fit`: sample_weight
- `SGDRegressor.score`: sample_weight

### signal

- `Pelt`: model (refused), min_size (default)
- `WaveletPacket.get_level`: decompose

### single_cell_data

- `SingleCellData.describe`: container, modalities
- `SingleCellData.set`: ordered, release, release_context, missing_code, category_offsets

### spectral

- `DiffusionMap.pseudotime`: allow_kendall_tau_shift
- `SpectralClustering`: n_init, eigen_tol, n_jobs, verbose, devices
- `SpectralEmbedding`: n_jobs

### split

- `BootstrapMethod`: batch, random_state
- `GroupKFold.get_n_splits`: groups, X, y
- `GroupShuffleSplit`: train_size
- `GroupShuffleSplit.get_n_splits`: groups, X, y
- `KFold.get_n_splits`: groups, X, y
- `LeaveOneGroupOut.get_n_splits`: X, y
- `LeaveOneOut.get_n_splits`: groups, y
- `LeavePGroupsOut.get_n_splits`: X, y
- `LeavePOut.get_n_splits`: groups, y
- `MonteCarloMethod`: batch
- `PermutationMethod`: batch
- `PredefinedSplit.get_n_splits`: groups, X, y
- `RepeatedKFold.get_n_splits`: groups, X, y
- `RepeatedStratifiedKFold.get_n_splits`: groups, X, y
- `ShuffleSplit`: train_size (refused)
- `ShuffleSplit.get_n_splits`: groups, X, y
- `StratifiedGroupKFold.get_n_splits`: groups, X, y
- `StratifiedKFold.get_n_splits`: groups, X, y
- `StratifiedShuffleSplit`: train_size
- `StratifiedShuffleSplit.get_n_splits`: groups, X, y
- `TimeSeriesSplit`: max_train_size, test_size, gap
- `TimeSeriesSplit.get_n_splits`: groups, X, y

### statespace

- `KalmanFilter`: observation_offsets, random_state, em_vars, n_dim_state, n_dim_obs
- `KalmanFilter.filter_update`: transition_covariance, observation_matrix, observation_offset, observation_covariance
- `UnobservedComponents`: trend, stochastic_level, stochastic_trend
- `UnobservedComponents.fit`: includes_fixed, full_output, disp, optim_score (refused), optim_hessian
- `UnobservedComponents.predict`: signal_only
- `UnscentedKalmanFilter`: alpha, beta, kappa

### survival

- `CoxPHFitter`: strata, alpha
- `CoxPHFitter.compute_residuals`: entry
- `CoxPHFitter.fit`: cluster, initial_point, timeline, show_progress, batch_mode
- `CoxPHFitter.predict_cumulative_hazard`: strata
- `CoxPHFitter.predict_expectation`: strata
- `CoxPHFitter.predict_log_partial_hazard`: strata
- `CoxPHFitter.predict_median`: strata
- `CoxPHFitter.predict_partial_hazard`: strata (refused)
- `CoxPHFitter.predict_percentile`: strata
- `KaplanMeierFitter`: label
- `KaplanMeierFitter.cumulative_density_at_times`: label, interpolate
- `KaplanMeierFitter.fit`: timeline, label, ci_labels
- `KaplanMeierFitter.fit_right_censoring`: timeline, entry, label, alpha, ci_labels, weights
- `KaplanMeierFitter.predict`: interpolate
- `KaplanMeierFitter.survival_function_at_times`: label, interpolate

### survx

- `AalenJohansenFitter`: jitter_level, seed
- `AalenJohansenFitter.cumulative_density_at_times`: label
- `AalenJohansenFitter.fit`: label, alpha, ci_labels
- `CauseSpecificCoxFitter`: penalizer, l1_ratio, alpha
- `ExponentialAFTFitter`: alpha, penalizer, l1_ratio
- `ExponentialAFTFitter.fit`: weights, ancillary, fit_options, initial_point
- `ExponentialAFTFitter.predict_cumulative_hazard`: ancillary
- `ExponentialAFTFitter.predict_expectation`: ancillary
- `ExponentialAFTFitter.predict_median`: ancillary
- `ExponentialAFTFitter.predict_percentile`: ancillary
- `ExponentialAFTFitter.predict_survival_function`: ancillary
- `FineGrayFitter`: l1_ratio, alpha
- `LogLogisticAFTFitter`: alpha, penalizer, l1_ratio, fit_intercept, model_ancillary
- `LogLogisticAFTFitter.fit`: weights, ancillary, fit_options, initial_point
- `LogLogisticAFTFitter.predict_cumulative_hazard`: ancillary
- `LogLogisticAFTFitter.predict_expectation`: ancillary
- `LogLogisticAFTFitter.predict_median`: ancillary
- `LogLogisticAFTFitter.predict_percentile`: ancillary
- `LogLogisticAFTFitter.predict_survival_function`: ancillary
- `LogNormalAFTFitter`: alpha, l1_ratio, fit_intercept, model_ancillary
- `LogNormalAFTFitter.fit`: weights, fit_options, initial_point
- `LogNormalAFTFitter.predict_cumulative_hazard`: ancillary
- `LogNormalAFTFitter.predict_expectation`: ancillary
- `LogNormalAFTFitter.predict_median`: ancillary
- `LogNormalAFTFitter.predict_percentile`: ancillary
- `RandomSurvivalForest`: n_jobs, verbose, min_impurity_decrease
- `RandomSurvivalForest.predict_cumulative_hazard_function`: return_array
- `RandomSurvivalForest.predict_survival_function`: return_array (default)
- `WeibullAFTFitter`: alpha, l1_ratio (refused), fit_intercept
- `WeibullAFTFitter.fit`: fit_options, initial_point
- `WeibullAFTFitter.predict_cumulative_hazard`: ancillary
- `WeibullAFTFitter.predict_expectation`: ancillary
- `WeibullAFTFitter.predict_median`: ancillary
- `WeibullAFTFitter.predict_percentile`: ancillary
- `WeibullAFTFitter.predict_survival_function`: ancillary

### tree

- `DecisionTreeClassifier`: min_samples_split, max_features, min_impurity_decrease, n_bins
- `DecisionTreeClassifier.apply`: check_input
- `DecisionTreeClassifier.cost_complexity_pruning_path`: sample_weight
- `DecisionTreeClassifier.decision_path`: check_input
- `DecisionTreeClassifier.fit`: check_input
- `DecisionTreeClassifier.predict`: check_input
- `DecisionTreeClassifier.predict_proba`: check_input
- `DecisionTreeRegressor`: min_samples_split, max_features, min_impurity_decrease, n_bins
- `DecisionTreeRegressor.apply`: check_input
- `DecisionTreeRegressor.cost_complexity_pruning_path`: sample_weight
- `DecisionTreeRegressor.decision_path`: check_input
- `DecisionTreeRegressor.fit`: check_input
- `DecisionTreeRegressor.predict`: check_input
- `ExtraTreeClassifier`: criterion, splitter, max_depth, min_samples_split, min_samples_leaf, min_weight_fraction_leaf, max_leaf_nodes, min_impurity_decrease, class_weight, ccp_alpha, monotonic_cst, inference_engine
- `ExtraTreeClassifier.apply`: check_input
- `ExtraTreeClassifier.cost_complexity_pruning_path`: sample_weight
- `ExtraTreeClassifier.decision_path`: check_input
- `ExtraTreeClassifier.fit`: check_input
- `ExtraTreeClassifier.predict`: check_input
- `ExtraTreeClassifier.predict_proba`: check_input
- `ExtraTreeClassifier.score`: sample_weight
- `ExtraTreeRegressor`: max_depth, min_weight_fraction_leaf, max_features (default), min_impurity_decrease, max_leaf_nodes, ccp_alpha, monotonic_cst, inference_engine
- `ExtraTreeRegressor.apply`: check_input
- `ExtraTreeRegressor.cost_complexity_pruning_path`: sample_weight
- `ExtraTreeRegressor.decision_path`: check_input
- `ExtraTreeRegressor.fit`: check_input
- `ExtraTreeRegressor.predict`: check_input
- `ExtraTreeRegressor.score`: sample_weight

### trees_extra

- `RandomTreesEmbedding`: min_samples_leaf, max_leaf_nodes, min_impurity_decrease, n_jobs, verbose
- `RandomTreesEmbedding.fit_transform`: sample_weight
- `RandomTreesEmbedding.get_feature_names_out`: input_features

### tsne

- `TSNE`: n_iter_without_progress (refused), metric_params, verbose, angle, n_jobs, post_exaggeration_learning_rate_factor
- `TSNE.get_feature_names_out`: input_features

### xcluster

- `AffinityPropagation`: max_iter (refused), convergence_iter, copy, verbose
- `BayesianGaussianMixture`: tol, reg_covar, n_init, verbose, verbose_interval
- `BisectingKMeans`: max_iter, verbose, tol, copy_x, algorithm
- `BisectingKMeans.fit_predict`: sample_weight
- `BisectingKMeans.fit_transform`: sample_weight
- `BisectingKMeans.get_feature_names_out`: input_features
- `BisectingKMeans.score`: sample_weight
- `FlowSOM`: mst, alpha, importance, random_state
- `Harmony`: sigma, alpha, epsilon_cluster, epsilon_harmony
- `MeanShift`: n_jobs
- `MiniBatchKMeans`: verbose, init_size, n_init
- `MiniBatchKMeans.fit_predict`: sample_weight
- `MiniBatchKMeans.fit_transform`: sample_weight
- `MiniBatchKMeans.get_feature_names_out`: input_features
- `MiniBatchKMeans.score`: sample_weight
- `OPTICS`: xi, predecessor_correction, min_cluster_size, memory, n_jobs
- `SelfOrganizingMap`: alpha, map, importance

### xdecomp

- `AlternatingLeastSquares.fit`: show_progress
- `BernoulliRBM`: verbose
- `BernoulliRBM.get_feature_names_out`: input_features
- `ClassicalMDS`: metric_params
- `DictionaryLearning`: tol, n_jobs, verbose, split_sign, positive_code, positive_dict, transform_max_iter
- `DictionaryLearning.get_feature_names_out`: input_features
- `EllipticEnvelope`: store_precision, assume_centered
- `EllipticEnvelope.error_norm`: scaling, squared
- `EllipticEnvelope.score`: sample_weight
- `FactorAnalysis`: copy, noise_variance_init
- `FactorAnalysis.get_feature_names_out`: input_features
- `FastICA`: tol
- `FastICA.get_feature_names_out`: input_features
- `FastICA.inverse_transform`: copy
- `FastICA.transform`: copy
- `GaussianRandomProjection`: eps
- `GaussianRandomProjection.get_feature_names_out`: input_features
- `IncrementalPCA`: copy
- `IncrementalPCA.get_feature_names_out`: input_features
- `IncrementalPCA.partial_fit`: check_input
- `Isomap`: tol (default), n_jobs
- `Isomap.get_feature_names_out`: input_features
- `LatentDirichletAllocation`: doc_topic_prior, topic_word_prior, learning_offset, perp_tol, mean_change_tol, max_doc_update_iter, n_jobs, verbose
- `LatentDirichletAllocation.fit_transform`: normalize
- `LatentDirichletAllocation.get_feature_names_out`: input_features
- `LatentDirichletAllocation.perplexity`: sub_sampling (default)
- `LatentDirichletAllocation.transform`: normalize (default)
- `LocallyLinearEmbedding`: reg, hessian_tol, modified_tol, n_jobs
- `LocallyLinearEmbedding.get_feature_names_out`: input_features
- `MDS`: verbose, eps, n_jobs, normalized_stress
- `MDS.fit_transform`: init
- `MinCovDet.error_norm`: norm, scaling, squared
- `MiniBatchDictionaryLearning`: n_jobs, verbose, split_sign, positive_code, positive_dict, transform_max_iter, tol, max_no_improvement
- `MiniBatchDictionaryLearning.get_feature_names_out`: input_features
- `MiniBatchNMF`: max_no_improvement (refused), fresh_restarts_max_iter, verbose
- `MiniBatchNMF.get_feature_names_out`: input_features
- `MiniBatchSparsePCA`: alpha (default), ridge_alpha, verbose, shuffle, n_jobs, tol, max_no_improvement
- `MiniBatchSparsePCA.get_feature_names_out`: input_features
- `NMF`: alpha_W, alpha_H, l1_ratio, verbose, shuffle
- `NMF.get_feature_names_out`: input_features
- `SparseCoder`: n_jobs, transform_max_iter
- `SparseCoder.get_feature_names_out`: input_features
- `SparsePCA`: ridge_alpha, tol, n_jobs, U_init, V_init, verbose
- `SparsePCA.get_feature_names_out`: input_features
- `SparseRandomProjection`: eps
- `SparseRandomProjection.get_feature_names_out`: input_features

### xlinear

- `ARDRegression`: tol, alpha_1, alpha_2, lambda_1, lambda_2, threshold_lambda, fit_intercept, copy_X, verbose
- `ARDRegression.predict`: return_std
- `ARDRegression.score`: sample_weight
- `BayesianRidge`: tol, alpha_1, alpha_2, lambda_1, lambda_2, alpha_init, lambda_init, fit_intercept, copy_X, verbose
- `BayesianRidge.predict`: return_std
- `BayesianRidge.score`: sample_weight
- `ElasticNetCV`: eps, fit_intercept (refused), precompute (refused), tol, copy_X, verbose, n_jobs, positive
- `ElasticNetCV.fit`: sample_weight
- `ElasticNetCV.score`: sample_weight
- `GammaRegressor`: fit_intercept, verbose
- `GammaRegressor.fit`: sample_weight
- `GammaRegressor.score`: sample_weight
- `HuberRegressor`: fit_intercept, tol
- `HuberRegressor.score`: sample_weight
- `IsotonicRegression`: y_max
- `IsotonicRegression.fit_transform`: sample_weight
- `IsotonicRegression.get_feature_names_out`: input_features
- `IsotonicRegression.score`: sample_weight
- `Lars`: verbose, copy_X
- `Lars.score`: sample_weight
- `LarsCV`: verbose, max_n_alphas, n_jobs, eps, copy_X
- `LarsCV.score`: sample_weight
- `LassoCV`: eps, tol, copy_X, verbose, n_jobs
- `LassoCV.fit`: sample_weight
- `LassoCV.score`: sample_weight
- `LassoLars`: verbose, eps, copy_X, fit_path
- `LassoLars.score`: sample_weight
- `LassoLarsCV`: verbose, max_n_alphas, n_jobs, eps, copy_X, positive
- `LassoLarsCV.score`: sample_weight
- `LassoLarsIC`: criterion (default), verbose, eps, copy_X
- `LassoLarsIC.fit`: copy_X
- `LassoLarsIC.score`: sample_weight
- `LogisticRegressionCV`: n_jobs, verbose
- `PoissonRegressor`: verbose
- `QuantileRegressor`: tol (default)
- `QuantileRegressor.score`: sample_weight
- `RidgeCV`: gcv_mode
- `RidgeClassifier`: copy_X, random_state
- `TweedieRegressor`: fit_intercept, verbose
- `TweedieRegressor.fit`: sample_weight
- `TweedieRegressor.score`: sample_weight

### xneighbors

- `AdditiveChi2Sampler.get_feature_names_out`: input_features
- `KNNImputer`: copy, keep_empty_features
- `KNNImputer.get_feature_names_out`: input_features
- `KernelCenterer.get_feature_names_out`: input_features
- `KernelCenterer.transform`: copy
- `KernelPCA`: degree (refused), coef0 (refused), kernel_params, remove_zero_eig, random_state, copy_X, n_jobs
- `KernelPCA.get_feature_names_out`: input_features
- `LabelPropagation`: n_jobs
- `LabelPropagation.score`: sample_weight
- `LabelSpreading`: n_jobs
- `LabelSpreading.score`: sample_weight
- `LocalOutlierFactor`: metric, n_jobs
- `LocalOutlierFactor.kneighbors`: n_neighbors, return_distance (default)
- `LocalOutlierFactor.kneighbors_graph`: n_neighbors
- `NearestCentroid.score`: sample_weight
- `OneClassSVM`: degree (refused), coef0 (refused), tol (refused), shrinking, cache_size, verbose, max_iter (refused)
- `OneClassSVM.fit_predict`: sample_weight
- `PolynomialCountSketch.get_feature_names_out`: input_features
- `SVGP`: jitter
- `SVGP.score`: sample_weight
- `SkewedChi2Sampler.get_feature_names_out`: input_features
