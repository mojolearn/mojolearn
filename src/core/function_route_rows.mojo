# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FUNCTION ROUTE ROWS' DISPATCH (moved out of core/function_route.mojo unchanged, statement for statement, by lane
split-build, 2026-12-08): `function_rows_route(table)`, the route of one entry table on this library's column (the
metrics tables' rows, now core/function_rows_metrics.mojo, then every core/function_rows_<lane>.mojo), asked ONCE PER
FUNCTION PER PROCESS by
core/function_route.mojo `_plan_build`. core/function_route.mojo's module note describes the rows' form.

WHY ITS OWN FILE. This module is the one place the function route imports the rows files (and through them every
function family's entries and kernels). The split C library (core/split_unit.mojo, `tools/ops/capi_build.sh --split`)
stages capi/split/front/core/function_route_rows.mojo over this file, so the front library's function route asks the
family unit that holds the rows instead of compiling them in; the plan table, the call and the sizing in
core/function_route.mojo are the same file in both builds. The single-unit build compiles exactly what it compiled
before the move. A wiring lane adds its import and its two dispatch lines HERE.
"""
from core.member_route_rule import member_route_column_name
from core.function_route_type import FunctionRoute
# the metrics tables (the template rows, core/function_route.mojo's own before lane split-build moved them to a rows
# file of their own, unchanged) and the x_metrics program entry of each column
from metricsfn.function_rows_metrics import fn_metrics_route_serves, fn_metrics_route, FN_METRICS_ROUTE_TABLES
# ---- the rows files' imports (W1 / W2 add one line per core/function_rows_<lane>.mojo)
# lane FORMATS (wired by P3-W1-AUDIT, p3-formats-RESULT.md SHARED NEED 3): `supported_formats`' table
from formats.function_rows_formats import fn_formats_route_serves, fn_formats_route, FN_FORMATS_ROUTE_TABLES
# lane F9 (wired by W1C-CAPI, p3-f9-RESULT.md WIRING LINES): the runtime and tsa stationarity tables
from tsa.function_rows_f9 import fn_f9_route_serves, fn_f9_route, FN_F9_ROUTE_TABLES
# lane M-GBDT (wired by W1C-CAPI, audit-p3-m-gbdt-RESULT.md WIRING LINES): catboost_auto_learning_rate's table
from gbdt.function_rows_p3gbdt import fn_p3gbdt_route_serves, fn_p3gbdt_route, FN_P3GBDT_ROUTE_TABLES
# ---- the second batch (wired by W2-CAPI, 2026-12-06: each lane's audited WIRING LINES; every rows file keeps its device
#      tables behind `comptime if MEMBER_ROUTE_COLUMN_HOST`, so a CPU library elaborates none of them)
# lane F1 / F1b: the metrics function table (46 ops; its own cluster / R2 companions)
from metricsfn.function_rows_f1 import fn_f1_route_serves, fn_f1_route, FN_F1_ROUTE_TABLES
# lane F2a: stats, preprocessing functions (lane w822: a rows file per unit of the split library: the statistics, the
# distributions' fits, the preprocessing functions)
from metricsfn.function_rows_f2a import fn_f2a_route_serves, fn_f2a_route, FN_F2A_ROUTE_TABLES
from metricsfn.function_rows_stats_fit import fn_stats_fit_route_serves, fn_stats_fit_route, FN_STATS_FIT_ROUTE_TABLES
from metricsfn.function_rows_prep_fn import fn_prep_fn_route_serves, fn_prep_fn_route, FN_PREP_FN_ROUTE_TABLES
# lane w530-t20: the plain-array quantile family (x_prep/order_stats_entry.mojo; the metricsfn unit serves it)
from x_prep.function_rows_order_stats import fn_order_stats_route_serves, fn_order_stats_route, FN_ORDER_STATS_ROUTE_TABLES
# lane w818: scikit-learn's numerical utilities (x_prep/utils_fn_entry.mojo; the metricsfn unit serves it)
from x_prep.function_rows_utils import fn_utils_route_serves, fn_utils_route, FN_UTILS_ROUTE_TABLES
from metricsfn.function_rows_special_tails import (  # lane w530-t2: scipy.special tails, scipy.stats distributions
    fn_special_tails_route_serves, fn_special_tails_route, FN_SPECIAL_TAILS_ROUTE_TABLES,
)
# lane w822: the tail table and the summaries by law range (core/law_ranges.mojo), a rows file per unit, and the objects
from metricsfn.function_rows_tails_further import (
    fn_tails_further_route_serves, fn_tails_further_route, FN_TAILS_FURTHER_ROUTE_TABLES,
)
from metricsfn.function_rows_tails_last import (
    fn_tails_last_route_serves, fn_tails_last_route, FN_TAILS_LAST_ROUTE_TABLES,
)
from metricsfn.function_rows_stats_dist import (
    fn_stats_dist_route_serves, fn_stats_dist_route, FN_STATS_DIST_ROUTE_TABLES,
)
from metricsfn.function_rows_dist_further import (
    fn_dist_further_route_serves, fn_dist_further_route, FN_DIST_FURTHER_ROUTE_TABLES,
)
from metricsfn.function_rows_dist_last import fn_dist_last_route_serves, fn_dist_last_route, FN_DIST_LAST_ROUTE_TABLES
from metricsfn.function_rows_dist_law import fn_dist_law_route_serves, fn_dist_law_route, FN_DIST_LAW_ROUTE_TABLES
# lane F2b: survival functions, scorecard
from survival.function_rows_f2b import fn_f2b_route_serves, fn_f2b_route, FN_F2B_ROUTE_TABLES
# lane F3a: linalg, linalg_fast
from decomposition.function_rows_f3a import fn_f3a_route_serves, fn_f3a_route, FN_F3A_ROUTE_TABLES
# lane w530-t8: linalg.eigh_tridiagonal / eigvalsh_tridiagonal (decomposition/tridiag_fn_entry.mojo; the decomposition unit serves it)
from decomposition.function_rows_tridiag import fn_tridiag_route_serves, fn_tridiag_route, FN_TRIDIAG_ROUTE_TABLES
# lane w729: linalg.eig / eigvals / schur / hessenberg (decomposition/eig_general_fn_entry.mojo; the decomposition unit)
from decomposition.function_rows_eig_general import (
    fn_eig_general_route_serves, fn_eig_general_route, FN_EIG_GENERAL_ROUTE_TABLES,
)
# lane w746: linalg's matrix functions and equations, structured solves and special matrices (the decomposition unit)
from decomposition.function_rows_linalg_matrix import (
    fn_linalg_matrix_route_serves, fn_linalg_matrix_route, FN_LINALG_MATRIX_ROUTE_TABLES,
)
# lane w764: scipy.interpolate's functions (interpolate/fn_entry.mojo; the decomposition unit)
from interpolate.function_rows_interpolate import (
    fn_interpolate_route_serves, fn_interpolate_route, FN_INTERPOLATE_ROUTE_TABLES,
)
# lane w1188: sparse.linalg's linear operators (operators/operator_fn_entry.mojo; the operators unit)
from operators.function_rows_operators import fn_operators_route_serves, fn_operators_route, FN_OPERATORS_ROUTE_TABLES
# lane w1204: algebraic multigrid (multigrid/multigrid_fn_entry.mojo; the multigrid unit)
from multigrid.function_rows_multigrid import fn_multigrid_route_serves, fn_multigrid_route, FN_MULTIGRID_ROUTE_TABLES
# lane w1238: scipy.sparse's matrix types (sparse/array_entry.mojo; the sparsearrays unit)
from sparse.function_rows_sparse_arrays import (
    fn_sparse_arrays_route_serves, fn_sparse_arrays_route, FN_SPARSE_ARRAYS_ROUTE_TABLES,
)
# lane w1211: the catalog of the operations (catalog/catalog_entry.mojo; the unit catalog serves it and holds nothing else)
from catalog.function_rows_catalog import fn_catalog_route_serves, fn_catalog_route, FN_CATALOG_ROUTE_TABLES
# lane w1236: linalg.interpolative (interpolative/interpolative_fn_entry.mojo; the interpolative unit)
from interpolative.function_rows_interpolative import (
    fn_interpolative_route_serves, fn_interpolative_route, FN_INTERPOLATIVE_ROUTE_TABLES,
)
# lane w1234: finite elements (fem/fem_entry.mojo; the unit fem serves it and holds nothing else)
from fem.function_rows_fem import fn_fem_route_serves, fn_fem_route, FN_FEM_ROUTE_TABLES
# lane w1299: controlled differential equations (cde/cde_entry.mojo; the unit cde serves it and holds nothing else)
from cde.function_rows_cde import fn_cde_route_serves, fn_cde_route, FN_CDE_ROUTE_TABLES
# lane S6: Hamiltonian and Lagrangian mechanics (mechanics/mechanics_entry.mojo; the unit mechanics serves it and holds nothing else)
from mechanics.function_rows_mechanics import fn_mechanics_route_serves, fn_mechanics_route, FN_MECHANICS_ROUTE_TABLES
# lane F3b: fft, decomposition functions
from decomposition.function_rows_f3b import fn_f3b_route_serves, fn_f3b_route, FN_F3B_ROUTE_TABLES
# the FFT table (moved out of f3b unchanged by lane untangle2-map: the signal unit serves it)
from x_fft.function_rows_fft import fn_fft_route_serves, fn_fft_route, FN_FFT_ROUTE_TABLES
# lane w530-t5: special.logsumexp / softmax / log_softmax (core/lse_fn_entry.mojo; the special unit serves it)
from signal.function_rows_special_lse import fn_special_lse_route_serves, fn_special_lse_route, FN_SPECIAL_LSE_ROUTE_TABLES
# lane w744: special's gamma, error-function, integral, elementary and Bessel functions (core/special_elem_entry.mojo;
# the special unit serves it)
from signal.function_rows_special_elem import (
    fn_special_elem_route_serves, fn_special_elem_route, FN_SPECIAL_ELEM_ROUTE_TABLES,
)
# lane w530-t20: the plain-array cumsum / cumprod (autograd/array_cum_entry.mojo; the special unit serves it)
from autograd.function_rows_array_cum import fn_array_cum_route_serves, fn_array_cum_route, FN_ARRAY_CUM_ROUTE_TABLES
# lane F4: signal; image, medimg, neuralops, the patches and ndimage (their own rows file since lane w860)
from signal.function_rows_f4 import fn_f4_route_serves, fn_f4_route, FN_F4_ROUTE_TABLES
from image.function_rows_image import fn_image_route_serves, fn_image_route, FN_IMAGE_ROUTE_TABLES
# lane F5: pharmadev, pharmacometrics; astro and pde; portfolio, optimize, integrate and the density's distribution; mcrisk
# (a rows file per unit since lane w860)
from pkpd.function_rows_f5 import fn_f5_route_serves, fn_f5_route, FN_F5_ROUTE_TABLES
from astro.function_rows_astro import fn_astro_route_serves, fn_astro_route, FN_ASTRO_ROUTE_TABLES
from optimize.function_rows_optimize import fn_optimize_route_serves, fn_optimize_route, FN_OPTIMIZE_ROUTE_TABLES
from optimize.function_rows_integrate import fn_integrate_route_serves, fn_integrate_route, FN_INTEGRATE_ROUTE_TABLES
from mcrisk.function_rows_mcrisk import fn_mcrisk_route_serves, fn_mcrisk_route, FN_MCRISK_ROUTE_TABLES
# lane F6a: conformal, causal, resample
from conformal.function_rows_f6a import fn_f6a_route_serves, fn_f6a_route
# lane untangle2-meta (O6): the causal table of F6a, its own rows file (the stats unit's)
from causal.function_rows_f6c import fn_f6c_route_serves, fn_f6c_route, FN_F6C_ROUTE_TABLES
# audit untangle2-meta (2026-12-09): the no-route refusal keeps its old text exactly (conformal, causal, resample), so it
# names F6a's two tables by the ABI words fn_f6a_route_serves compares (the same strings FN_F6A_ROUTE_TABLES lists)
from conformal.fn_entry import CONF_FN_ABI
from resample.fn_entry import RS_FN_ABI
# lane F6b: bayes, chem, geostat functions
from bayes.function_rows_f6b import fn_f6b_route_serves, fn_f6b_route, FN_F6B_ROUTE_TABLES
# lane F7: manifold functions and the classes' function forms; lane w981: the graph functions' row in a file (and a
# unit of the split library) of its own, asked first as it was the first compare of the F7 rows
from decomposition.function_rows_graph import fn_graph_route_serves, fn_graph_route, FN_GRAPH_ROUTE_TABLES
from decomposition.function_rows_f7 import fn_f7_route_serves, fn_f7_route, FN_F7_ROUTE_TABLES
# lane w520-s3a: the cluster unit's table (the clustering fits' steps as scikit-learn's functions)
from cluster.function_rows_cluster import fn_cluster_route_serves, fn_cluster_route, FN_CLUSTER_ROUTE_TABLES
# lane w530-t9: cluster.hierarchy functions (linkage, fcluster, cophenet, leaves_list, inconsistent), the same unit
from hierarchy.function_rows_hierarchy import fn_hierarchy_route_serves, fn_hierarchy_route, FN_HIERARCHY_ROUTE_TABLES
# lane w740: sparse.linalg's solvers (cg .. svds; spectral/sparse_linalg_fn_entry.mojo), the same unit
from spectral.function_rows_sparse_linalg import (
    fn_sparse_linalg_route_serves, fn_sparse_linalg_route, FN_SPARSE_LINALG_ROUTE_TABLES,
)
# lane w786: sparse.linalg's direct solves, functions and norms (decomposition/sparse_direct_fn_entry.mojo; the
# decomposition unit serves it)
from decomposition.function_rows_sparse_direct import (
    fn_sparse_direct_route_serves, fn_sparse_direct_route, FN_SPARSE_DIRECT_ROUTE_TABLES,
)
# lane F8: model_selection functions
from model_selection.function_rows_f8 import fn_f8_route_serves, fn_f8_route, FN_F8_ROUTE_TABLES
# lane w550-a3: the linear-model functions (ridge_regression, lars_path, lars_path_gram, lasso_path, enet_path,
# isotonic_regression, check_increasing, l1_min_c), unit linear
from x_linear.function_rows_linear_model import (
    fn_linear_model_route_serves, fn_linear_model_route, FN_LINEAR_MODEL_ROUTE_TABLES,
)
# lane N-NLME: pharmacometrics.read_nmtran / write
from nlme.function_rows_p3nlme import fn_p3nlme_route_serves, fn_p3nlme_route, FN_P3NLME_ROUTE_TABLES
# lane NEW-SIGNAL: the spectral table
from signal.function_rows_new_signal import fn_new_signal_route_serves, fn_new_signal_route, FN_NEW_SIGNAL_ROUTE_TABLES
# lanes w752, w752b, w804: scipy.signal's designs, responses, transforms and systems (their own rows file since lane w860)
from signal.function_rows_filters import fn_filters_route_serves, fn_filters_route, FN_FILTERS_ROUTE_TABLES
# lane NEW-CSP: the cross-spectral table
from signal.function_rows_new_csp import fn_new_csp_route_serves, fn_new_csp_route, FN_NEW_CSP_ROUTE_TABLES
# lane NEW-FINANCE: covariance; portfolio CVaR (a rows file each since lane w860)
from covariance.function_rows_covariance import fn_covariance_route_serves, fn_covariance_route, FN_COVARIANCE_ROUTE_TABLES
from portfolio.function_rows_new_finance import fn_new_finance_route_serves, fn_new_finance_route, FN_NEW_FINANCE_ROUTE_TABLES
# lane w530-t3: the pairwise distance functions (spatial.distance, metrics.pairwise_distances family)
from spatial.function_rows_distance import fn_distance_route_serves, fn_distance_route, FN_DISTANCE_ROUTE_TABLES
# lane NEW-BIOMED: time-varying Cox, the Cox path, ECG
from biomed.function_rows_biomed import fn_biomed_route_serves, fn_biomed_route, FN_BIOMED_ROUTE_TABLES
# lane w743: the sample generators (datasets.make_*)
from randstreams.function_rows_datasets import fn_datasets_route_serves, fn_datasets_route, FN_DATASETS_ROUTE_TABLES
# lane w750: optimize's root finding, global searches, older names and tools
from optimize.function_rows_search import (
    fn_optimize_search_route_serves, fn_optimize_search_route, FN_OPTIMIZE_SEARCH_ROUTE_TABLES,
)
# lane w550-a4: linear_model.orthogonal_mp, orthogonal_mp_gram
from x_linear.function_rows_linext import fn_linext_route_serves, fn_linext_route, FN_LINEXT_ROUTE_TABLES
# wave 1 of everything behind the C interface (lane wire-core, 2026-12-07; each lane's RESULT "WIRING"):
# lane NN1 (ops.gradcheck, BatchSource.seal), NN2b (the training functions), LM1 (lm_corpus), LM3 (the HF models'
# functions), misc-b (check, recipe, runtime), misc-a (model selection CV tools, host models), P1a (parallel classical),
# P1b (parallel ensemble / forecasting / GP / graph / preprocessing / model selection), P1c (cross_vendor)
from autograd.function_rows_nn1 import fn_nn1_route_serves, fn_nn1_route, FN_NN1_ROUTE_TABLES
from training.function_rows_nn2b import fn_nn2b_route_serves, fn_nn2b_route, FN_NN2B_ROUTE_TABLES
from tokenizer.function_rows_lm1 import fn_lm1_route_serves, fn_lm1_route, FN_LM1_ROUTE_TABLES
# lane w550-a17: feature_extraction.text's strings and utils.murmurhash3_32
from tokenizer.function_rows_textfeat import fn_textfeat_route_serves, fn_textfeat_route, FN_TEXTFEAT_ROUTE_TABLES
from transformer.function_rows_lm3 import fn_lm3_route_serves, fn_lm3_route, FN_LM3_ROUTE_TABLES
# the second wave (lane integ2): lm2b's LanguageModelTrainer.parameter_registry function table
from training.function_rows_lm2b import fn_lm2b_route_serves, fn_lm2b_route, FN_LM2B_ROUTE_TABLES
from autograd.function_rows_custom_evidence import (
    fn_custom_evidence_route_serves, fn_custom_evidence_route, FN_CUSTOM_EVIDENCE_ROUTE_TABLES,
)
from recipe.function_rows_misc_b import fn_misc_b_route_serves, fn_misc_b_route, FN_MISC_B_ROUTE_TABLES
from model_selection.function_rows_misca import fn_misca_route_serves, fn_misca_route, FN_MISCA_ROUTE_TABLES
# lane w520-d2: the estimator's devices (the drivers' entry) and the placement record (was p1a / p1b: the parallel_* functions)
from parallel.function_rows_devices import fn_devices_route_serves, fn_devices_route, FN_DEVICES_ROUTE_TABLES
from training.function_rows_p1c import fn_p1c_route_serves, fn_p1c_route, FN_P1C_ROUTE_TABLES
# the move lanes (lane wire5-core): lane recipe-core's verify_recipe (`verify --recipe` in core)
from recipe.function_rows_recipe import fn_recipe_route_serves, fn_recipe_route, FN_RECIPE_ROUTE_TABLES
# lane core-formats (W1): the medical-image formats table (core/function_rows_medimage.mojo, on lane/core-formats: this
# line compiles once that lane is merged into the same integration branch)
from formats.function_rows_medimage import fn_medimage_route_serves, fn_medimage_route, FN_MEDIMAGE_ROUTE_TABLES
# lane hdf5 (W1, wired by genfix4): the .h5ad reader (core/function_rows_h5ad.mojo)
from formats.function_rows_h5ad import fn_h5ad_route_serves, fn_h5ad_route, FN_H5AD_ROUTE_TABLES
# lane w818: the svmlight reader and writer (formats/svmlight_entry.mojo; the formats unit serves it)
from formats.function_rows_svmlight import fn_svmlight_route_serves, fn_svmlight_route, FN_SVMLIGHT_ROUTE_TABLES
# lane w1000: scipy.sparse's constructors and .npz files (formats/sparse_make_entry.mojo; the unit sparsemake) and
# scipy.spatial.transform (astro/rotation_entry.mojo; the unit rotations), each a unit of its own
from formats.function_rows_sparse_make import (
    fn_sparse_make_route_serves, fn_sparse_make_route, FN_SPARSE_MAKE_ROUTE_TABLES,
)
from astro.function_rows_rotation import fn_rotation_route_serves, fn_rotation_route, FN_ROTATION_ROUTE_TABLES
# lane w1189: the stochastic differential equations (sde/sde_entry.mojo; the unit sde serves them and holds nothing else)
from sde.function_rows_sde import fn_sde_route_serves, fn_sde_route, FN_SDE_ROUTE_TABLES
# lane w1202: the differential-algebraic equations (dae/dae_entry.mojo; the unit dae)
from dae.function_rows_dae import fn_dae_route_serves, fn_dae_route, FN_DAE_ROUTE_TABLES
# lane w1203: the delay equations (dde/dde_entry.mojo; the unit dde serves them and holds nothing else)
from dde.function_rows_dde import fn_dde_route_serves, fn_dde_route, FN_DDE_ROUTE_TABLES
# lane w1239: the orthogonal distance regression (odr/odr_fn_entry.mojo; the unit odr serves it and holds nothing else)
from odr.function_rows_odr import fn_odr_route_serves, fn_odr_route, FN_ODR_ROUTE_TABLES
# lane w1296: control (control/linear_fn_entry.mojo, traj_fn_entry.mojo; the unit control serves both tables and holds nothing else)
from control.function_rows_control import fn_control_route_serves, fn_control_route, FN_CONTROL_ROUTE_TABLES
# lane w1240: the numerical derivatives (differentiate/differentiate_entry.mojo; the unit differentiate serves them and holds nothing else)
from differentiate.function_rows_differentiate import (
    fn_differentiate_route_serves, fn_differentiate_route, FN_DIFFERENTIATE_ROUTE_TABLES,
)
# lane w1235: scipy.optimize.elementwise (optimize/elementwise_entry.mojo; the unit elementwise serves it and holds nothing else)
from optimize.function_rows_elementwise import (
    fn_elementwise_route_serves, fn_elementwise_route, FN_ELEMENTWISE_ROUTE_TABLES,
)
# lane w1242: the polynomials as values (orthopoly/orthopoly_fn_entry.mojo; the unit orthopoly serves them and holds nothing else)
from orthopoly.function_rows_orthopoly import fn_orthopoly_route_serves, fn_orthopoly_route, FN_ORTHOPOLY_ROUTE_TABLES
# lane w1237: stats.sampling (sampling/sampling_entry.mojo; the unit sampling serves it and holds nothing else)
from sampling.function_rows_sampling import fn_sampling_route_serves, fn_sampling_route, FN_SAMPLING_ROUTE_TABLES
# lane w1298: variational inference (vi/vi_fn_entry.mojo; the unit vi serves it and holds nothing else)
from vi.function_rows_vi import fn_vi_route_serves, fn_vi_route, FN_VI_ROUTE_TABLES
# lane w1243: scipy.constants' functions (constants/constants_entry.mojo; the unit constants), scipy.io's files (formats/io_entry.mojo;
# the unit fileio) and the pictures' coordinates (plots/plots_entry.mojo; the unit plots); each unit holds nothing else
from constants.function_rows_constants import fn_constants_route_serves, fn_constants_route, FN_CONSTANTS_ROUTE_TABLES
from formats.function_rows_io import fn_io_route_serves, fn_io_route, FN_IO_ROUTE_TABLES
from plots.function_rows_plots import fn_plots_route_serves, fn_plots_route, FN_PLOTS_ROUTE_TABLES
# lane w1292: the identification of dynamics (sindy/sindy_entry.mojo; the unit sindy serves it and holds nothing else)
from sindy.function_rows_sindy import fn_sindy_route_serves, fn_sindy_route, FN_SINDY_ROUTE_TABLES
# lane w1294: global sensitivity analysis (sensitivity/entry.mojo; the unit sensitivity serves it and holds nothing else)
from sensitivity.function_rows_sensitivity import fn_sensitivity_route_serves, fn_sensitivity_route, FN_SENSITIVITY_ROUTE_TABLES
# lane w1295: the convex layers (cvxlayers/cvxlayers_fn_entry.mojo; the unit cvxlayers serves them and holds nothing else)
from cvxlayers.function_rows_cvxlayers import fn_cvxlayers_route_serves, fn_cvxlayers_route, FN_CVXLAYERS_ROUTE_TABLES
# lane w1300: optimization over manifolds (manifoldopt/manifoldopt_entry.mojo; the unit manifoldopt serves it and holds nothing else)
from manifoldopt.function_rows_manifoldopt import (
    fn_manifoldopt_route_serves, fn_manifoldopt_route, FN_MANIFOLDOPT_ROUTE_TABLES,
)
# lane w1291: optimal transport (ot/ot_entry.mojo; the unit ot serves it and holds nothing else)
from ot.function_rows_ot import fn_ot_route_serves, fn_ot_route, FN_OT_ROUTE_TABLES
# lane w1361: machine learning on time series (tsml/tsml_entry.mojo; the unit tsml serves it and holds nothing else)
from tsml.function_rows_tsml import fn_tsml_route_serves, fn_tsml_route, FN_TSML_ROUTE_TABLES
# lanes w950, w970: matrix products with reduced operands (gemm/operand_fn_entry.mojo; the operands unit serves it and
# holds nothing else)
from decomposition.function_rows_operands import fn_fp8_route_serves, fn_fp8_route, FN_FP8_ROUTE_TABLES
# lane w970: the binary64 matrix product (gemm/f64_fn_entry.mojo; the doubles unit serves it and holds nothing else)
from decomposition.function_rows_doubles import fn_fp64_route_serves, fn_fp64_route, FN_FP64_ROUTE_TABLES
# lane extras-into-core (2026-12-09): the AnnData / MuData planner and the name and layout functions
# (formats/function_rows_single_cell.mojo)
from formats.function_rows_single_cell import (
    fn_single_cell_route_serves, fn_single_cell_route, FN_SINGLE_CELL_ROUTE_TABLES,
)
# lane wire6 (core-verify-commands W-VC1): the verify subcommands' table, its entry LATE-BOUND (the row imports no entry:
# core/function_rows_verify_commands.mojo module note)
from core.function_rows_verify_commands import (
    fn_verify_commands_route_serves, fn_verify_commands_route, FN_VERIFY_COMMANDS_ROUTE_TABLES,
)
# lane w530-t1 (task T1 of the expose list): the special functions' table (signal/function_rows_special.mojo)
from signal.function_rows_special import fn_special_route_serves, fn_special_route, FN_SPECIAL_ROUTE_TABLES
# lane w1290: Bayesian optimization (bayesopt/bayesopt_fn_entry.mojo; the unit bayesopt serves it and holds nothing else)
from bayesopt.function_rows_bayesopt import fn_bayesopt_route_serves, fn_bayesopt_route, FN_BAYESOPT_ROUTE_TABLES
# lane w1293: dynamic mode decomposition (dmd/dmd_fn_entry.mojo; the unit dmd serves it and holds nothing else)
from dmd.function_rows_dmd import fn_dmd_route_serves, fn_dmd_route, FN_DMD_ROUTE_TABLES
# lane w1297: polynomial chaos expansions (pce/pce_fn_entry.mojo; the unit pce serves them and holds nothing else)
from pce.function_rows_pce import fn_pce_route_serves, fn_pce_route, FN_PCE_ROUTE_TABLES
# lane w1365: reinforcement learning (rl/rl_fn_entry.mojo; the unit rl serves it and holds nothing else)
from rl.function_rows_rl import fn_rl_route_serves, fn_rl_route, FN_RL_ROUTE_TABLES
# lane w1364: bandits and off-policy evaluation (bandits/bandits_fn_entry.mojo; the unit bandits serves them and holds nothing else)
from bandits.function_rows_bandits import fn_bandits_route_serves, fn_bandits_route, FN_BANDITS_ROUTE_TABLES
# lane w1360: multi-objective optimization (moo/moo_fn_entry.mojo; the unit moo serves it and holds nothing else)
from moo.function_rows_moo import fn_moo_route_serves, fn_moo_route, FN_MOO_ROUTE_TABLES
# lane w1362: tensor decompositions (tensordec/tensordec_fn_entry.mojo; the unit tensordec serves them and holds nothing else)
from tensordec.function_rows_tensordec import fn_tensor_route_serves, fn_tensor_route, FN_TENSOR_ROUTE_TABLES
# lane w1363: causal's instruments, panels, synthetic controls and forests (causalx/causalx_fn_entry.mojo; the unit causalx serves them)
from causalx.function_rows_causalx import fn_causalx_route_serves, fn_causalx_route, FN_CAUSALX_ROUTE_TABLES
# lane w1366: recommendation from interactions (recsys/recsys_entry.mojo; the unit recsys serves it and holds nothing else)
from recsys.function_rows_recsys import fn_recsys_route_serves, fn_recsys_route, FN_RECSYS_ROUTE_TABLES
# lane w1368: learning from a stream (streaming/streaming_fn_entry.mojo; the unit streaming serves it and holds nothing else)
from streaming.function_rows_streaming import fn_streaming_route_serves, fn_streaming_route, FN_STREAMING_ROUTE_TABLES
# lane S3: the ensemble Kalman methods (assimilation/ensemble_fn_entry.mojo; the unit assimilation serves them and holds nothing else)
from assimilation.function_rows_ensemble import fn_ensemble_route_serves, fn_ensemble_route, FN_ENSEMBLE_ROUTE_TABLES
# lane S18: integrate's continuation (continuation/continuation_entry.mojo; the unit continuation serves it and holds nothing else)
from continuation.function_rows_continuation import fn_continuation_route_serves, fn_continuation_route, FN_CONTINUATION_ROUTE_TABLES
# lane S15: pde's flows (flow/flow_entry.mojo; the unit flow serves them and holds nothing else)
from flow.function_rows_flow import fn_flow_route_serves, fn_flow_route, FN_FLOW_ROUTE_TABLES
# lane S9: the method of lines (mol/mol_entry.mojo; the unit mol serves it and holds nothing else)
from mol.function_rows_mol import fn_mol_route_serves, fn_mol_route, FN_MOL_ROUTE_TABLES
# lane S16: coupled problems (coupling/coupling_entry.mojo; the unit coupling serves it and holds nothing else)
from coupling.function_rows_coupling import fn_coupling_route_serves, fn_coupling_route, FN_COUPLING_ROUTE_TABLES
# lane S13: integrate's equation systems (equations/equations_entry.mojo; the unit equations serves them and holds nothing else)
from equations.function_rows_equations import fn_equations_route_serves, fn_equations_route, FN_EQUATIONS_ROUTE_TABLES

#: The metrics tables (core/function_route.mojo's own before the move; the refusal's words name them first).
comptime FUNCTION_ROUTE_OWN_TABLES = FN_METRICS_ROUTE_TABLES


def function_rows_unit(table: String) raises -> Int:
    """The library unit whose rows hold `table`: -1 here, the single library, whose rows are compiled in (lane w1110: the
    split form answers the unit, capi/split/front/core/function_route_rows.mojo, so that a session asks the unit that
    holds a function for that function's derivative rule: capi/mojolearn_core_capi.mojo `_function_reads_inside`,
    core/rule_route.mojo RULE_UNIT_OF). Once per function path per session that asks a gradient of it; no state."""
    return -1


def function_rows_route(table: String) raises -> FunctionRoute:
    """The route of `table` on this library's column: the metrics rows, then every rows file's, else a refusal naming
    the routed tables. Once per function per process (at its plan: core/function_route.mojo `_plan_build`)."""
    if fn_metrics_route_serves(table):
        return fn_metrics_route(table)
    # ---- the rows files' dispatch (W1 wires wave 1's, W2 wave 2's: two lines per core/function_rows_<lane>.mojo)
    #     if fn_<lane>_route_serves(table):
    #         return fn_<lane>_route(table)
    if fn_formats_route_serves(table):
        return fn_formats_route(table)
    if fn_f9_route_serves(table):
        return fn_f9_route(table)
    if fn_p3gbdt_route_serves(table):
        return fn_p3gbdt_route(table)
    # the second batch (W2-CAPI): one compare chain per table, once per function per process (at its plan)
    if fn_f1_route_serves(table):
        return fn_f1_route(table)
    if fn_special_tails_route_serves(table):
        return fn_special_tails_route(table)
    if fn_tails_further_route_serves(table):
        return fn_tails_further_route(table)
    if fn_tails_last_route_serves(table):
        return fn_tails_last_route(table)
    if fn_stats_dist_route_serves(table):
        return fn_stats_dist_route(table)
    if fn_dist_further_route_serves(table):
        return fn_dist_further_route(table)
    if fn_dist_last_route_serves(table):
        return fn_dist_last_route(table)
    if fn_dist_law_route_serves(table):
        return fn_dist_law_route(table)
    if fn_f2a_route_serves(table):
        return fn_f2a_route(table)
    if fn_stats_fit_route_serves(table):
        return fn_stats_fit_route(table)
    if fn_prep_fn_route_serves(table):
        return fn_prep_fn_route(table)
    if fn_order_stats_route_serves(table):
        return fn_order_stats_route(table)
    if fn_utils_route_serves(table):
        return fn_utils_route(table)
    if fn_f2b_route_serves(table):
        return fn_f2b_route(table)
    if fn_tridiag_route_serves(table):
        return fn_tridiag_route(table)
    if fn_eig_general_route_serves(table):
        return fn_eig_general_route(table)
    if fn_linalg_matrix_route_serves(table):
        return fn_linalg_matrix_route(table)
    if fn_f3a_route_serves(table):
        return fn_f3a_route(table)
    if fn_special_lse_route_serves(table):
        return fn_special_lse_route(table)
    if fn_special_elem_route_serves(table):
        return fn_special_elem_route(table)
    if fn_array_cum_route_serves(table):
        return fn_array_cum_route(table)
    if fn_fft_route_serves(table):
        return fn_fft_route(table)
    if fn_f3b_route_serves(table):
        return fn_f3b_route(table)
    if fn_f4_route_serves(table):
        return fn_f4_route(table)
    if fn_image_route_serves(table):
        return fn_image_route(table)
    if fn_astro_route_serves(table):
        return fn_astro_route(table)
    if fn_optimize_route_serves(table):
        return fn_optimize_route(table)
    if fn_integrate_route_serves(table):
        return fn_integrate_route(table)
    if fn_mcrisk_route_serves(table):
        return fn_mcrisk_route(table)
    if fn_f5_route_serves(table):
        return fn_f5_route(table)
    if fn_f6a_route_serves(table):
        return fn_f6a_route(table)
    if fn_f6c_route_serves(table):
        return fn_f6c_route(table)
    if fn_f6b_route_serves(table):
        return fn_f6b_route(table)
    if fn_cluster_route_serves(table):
        return fn_cluster_route(table)
    if fn_graph_route_serves(table):
        return fn_graph_route(table)
    if fn_f7_route_serves(table):
        return fn_f7_route(table)
    if fn_hierarchy_route_serves(table):
        return fn_hierarchy_route(table)
    if fn_sparse_linalg_route_serves(table):
        return fn_sparse_linalg_route(table)
    if fn_sparse_direct_route_serves(table):
        return fn_sparse_direct_route(table)
    if fn_f8_route_serves(table):
        return fn_f8_route(table)
    if fn_linear_model_route_serves(table):  # lane w550-a3
        return fn_linear_model_route(table)
    if fn_p3nlme_route_serves(table):
        return fn_p3nlme_route(table)
    if fn_new_signal_route_serves(table):
        return fn_new_signal_route(table)
    if fn_filters_route_serves(table):
        return fn_filters_route(table)
    if fn_new_csp_route_serves(table):
        return fn_new_csp_route(table)
    if fn_distance_route_serves(table):  # lane w530-t3
        return fn_distance_route(table)
    if fn_covariance_route_serves(table):
        return fn_covariance_route(table)
    if fn_new_finance_route_serves(table):
        return fn_new_finance_route(table)
    if fn_biomed_route_serves(table):
        return fn_biomed_route(table)
    if fn_linext_route_serves(table):  # lane w550-a4
        return fn_linext_route(table)
    # wave 1 of everything behind the C interface (lane wire-core, each lane's WIRING lines)
    if fn_nn1_route_serves(table):
        return fn_nn1_route(table)
    if fn_nn2b_route_serves(table):
        return fn_nn2b_route(table)
    if fn_lm1_route_serves(table):
        return fn_lm1_route(table)
    if fn_textfeat_route_serves(table):
        return fn_textfeat_route(table)
    if fn_lm3_route_serves(table):
        return fn_lm3_route(table)
    if fn_lm2b_route_serves(table):
        return fn_lm2b_route(table)
    if fn_custom_evidence_route_serves(table):
        return fn_custom_evidence_route(table)
    if fn_verify_commands_route_serves(table):
        return fn_verify_commands_route(table)  # lane wire6 (W-VC1), after custom_evidence
    if fn_misc_b_route_serves(table):
        return fn_misc_b_route(table)
    if fn_misca_route_serves(table):
        return fn_misca_route(table)
    if fn_devices_route_serves(table):
        return fn_devices_route(table)
    if fn_p1c_route_serves(table):
        return fn_p1c_route(table)
    # the move lanes (lane wire5-core, 2026-12-07): lane recipe-core's verify_recipe
    if fn_recipe_route_serves(table):
        return fn_recipe_route(table)
    if fn_medimage_route_serves(table):
        return fn_medimage_route(table)
    if fn_h5ad_route_serves(table):
        return fn_h5ad_route(table)
    if fn_svmlight_route_serves(table):
        return fn_svmlight_route(table)
    if fn_sparse_make_route_serves(table):
        return fn_sparse_make_route(table)
    if fn_rotation_route_serves(table):
        return fn_rotation_route(table)
    if fn_sde_route_serves(table):
        return fn_sde_route(table)
    if fn_dae_route_serves(table):
        return fn_dae_route(table)
    if fn_dde_route_serves(table):
        return fn_dde_route(table)
    if fn_odr_route_serves(table):
        return fn_odr_route(table)
    if fn_control_route_serves(table):
        return fn_control_route(table)
    if fn_elementwise_route_serves(table):
        return fn_elementwise_route(table)
    if fn_sampling_route_serves(table):
        return fn_sampling_route(table)
    if fn_fp8_route_serves(table):
        return fn_fp8_route(table)
    if fn_fp64_route_serves(table):
        return fn_fp64_route(table)
    if fn_single_cell_route_serves(table):
        return fn_single_cell_route(table)
    # lane w530-t1: the special functions (mojolearn.special)
    if fn_special_route_serves(table):
        return fn_special_route(table)
    if fn_datasets_route_serves(table):  # lane w743
        return fn_datasets_route(table)
    if fn_optimize_search_route_serves(table):  # lane w750
        return fn_optimize_search_route(table)
    if fn_interpolate_route_serves(table):  # lane w764
        return fn_interpolate_route(table)
    if fn_operators_route_serves(table):  # lane w1188
        return fn_operators_route(table)
    if fn_multigrid_route_serves(table):  # lane w1204
        return fn_multigrid_route(table)
    if fn_sparse_arrays_route_serves(table):  # lane w1238
        return fn_sparse_arrays_route(table)
    if fn_catalog_route_serves(table):  # lane w1211
        return fn_catalog_route(table)
    if fn_interpolative_route_serves(table):  # lane w1236
        return fn_interpolative_route(table)
    if fn_differentiate_route_serves(table):  # lane w1240
        return fn_differentiate_route(table)
    if fn_orthopoly_route_serves(table):  # lane w1242
        return fn_orthopoly_route(table)
    if fn_fem_route_serves(table):  # lane w1234
        return fn_fem_route(table)
    if fn_constants_route_serves(table):  # lane w1243
        return fn_constants_route(table)
    if fn_io_route_serves(table):  # lane w1243
        return fn_io_route(table)
    if fn_plots_route_serves(table):  # lane w1243
        return fn_plots_route(table)
    if fn_sindy_route_serves(table):  # lane w1292
        return fn_sindy_route(table)
    if fn_sensitivity_route_serves(table):  # lane w1294
        return fn_sensitivity_route(table)
    if fn_cvxlayers_route_serves(table):  # lane w1295
        return fn_cvxlayers_route(table)
    if fn_bayesopt_route_serves(table):  # lane w1290
        return fn_bayesopt_route(table)
    if fn_dmd_route_serves(table):  # lane w1293
        return fn_dmd_route(table)
    if fn_tensor_route_serves(table):  # lane w1362
        return fn_tensor_route(table)
    if fn_causalx_route_serves(table):  # lane w1363
        return fn_causalx_route(table)
    if fn_recsys_route_serves(table):  # lane w1366
        return fn_recsys_route(table)
    if fn_streaming_route_serves(table):  # lane w1368
        return fn_streaming_route(table)
    if fn_cde_route_serves(table):  # lane w1299
        return fn_cde_route(table)
    if fn_mechanics_route_serves(table):  # lane S6
        return fn_mechanics_route(table)
    if fn_pce_route_serves(table):  # lane w1297
        return fn_pce_route(table)
    if fn_rl_route_serves(table):  # lane w1365
        return fn_rl_route(table)
    if fn_bandits_route_serves(table):  # lane w1364
        return fn_bandits_route(table)
    if fn_moo_route_serves(table):  # lane w1360
        return fn_moo_route(table)
    if fn_ensemble_route_serves(table):  # lane S3
        return fn_ensemble_route(table)
    if fn_continuation_route_serves(table):  # lane S18
        return fn_continuation_route(table)
    if fn_flow_route_serves(table):  # lane S15
        return fn_flow_route(table)
    if fn_mol_route_serves(table):  # lane S9
        return fn_mol_route(table)
    if fn_coupling_route_serves(table):  # lane S16
        return fn_coupling_route(table)
    if fn_equations_route_serves(table):  # lane S13
        return fn_equations_route(table)
    if fn_vi_route_serves(table):  # lane w1298
        return fn_vi_route(table)
    if fn_manifoldopt_route_serves(table):  # lane w1300
        return fn_manifoldopt_route(table)
    if fn_ot_route_serves(table):  # lane w1291
        return fn_ot_route(table)
    if fn_tsml_route_serves(table):  # lane w1361
        return fn_tsml_route(table)
    return FunctionRoute.refused("NotImplementedError: mojolearn core: the function entry table '" + table
        + "' has no route in this library (" + member_route_column_name() + "); routed: " + FUNCTION_ROUTE_OWN_TABLES
        + ", " + FN_BAYESOPT_ROUTE_TABLES
        + ", " + FN_PCE_ROUTE_TABLES + ", " + FN_RL_ROUTE_TABLES
        + ", " + FN_MOO_ROUTE_TABLES + ", " + FN_ENSEMBLE_ROUTE_TABLES + ", " + FN_EQUATIONS_ROUTE_TABLES + ", " + FN_FLOW_ROUTE_TABLES
        + ", " + FN_CONTINUATION_ROUTE_TABLES
        + ", " + FN_FORMATS_ROUTE_TABLES + ", " + FN_F9_ROUTE_TABLES + ", " + FN_P3GBDT_ROUTE_TABLES + ", "
        + FN_F1_ROUTE_TABLES + ", " + FN_SPECIAL_TAILS_ROUTE_TABLES + ", " + FN_TAILS_FURTHER_ROUTE_TABLES
        + ", " + FN_TAILS_LAST_ROUTE_TABLES + ", " + FN_STATS_DIST_ROUTE_TABLES + ", " + FN_DIST_FURTHER_ROUTE_TABLES
        + ", " + FN_DIST_LAST_ROUTE_TABLES + ", " + FN_DIST_LAW_ROUTE_TABLES + ", " + FN_F2A_ROUTE_TABLES
        + ", " + FN_STATS_FIT_ROUTE_TABLES + ", " + FN_PREP_FN_ROUTE_TABLES + ", " + FN_ORDER_STATS_ROUTE_TABLES + ", "
        + FN_UTILS_ROUTE_TABLES + ", " + FN_SVMLIGHT_ROUTE_TABLES + ", " + FN_FP8_ROUTE_TABLES + ", "
        + FN_FP64_ROUTE_TABLES + ", " + FN_SPARSE_MAKE_ROUTE_TABLES + ", " + FN_ROTATION_ROUTE_TABLES + ", " + FN_SDE_ROUTE_TABLES + ", "
        + FN_DAE_ROUTE_TABLES + ", " + FN_DDE_ROUTE_TABLES + ", " + FN_ODR_ROUTE_TABLES + ", " + FN_DIFFERENTIATE_ROUTE_TABLES + ", "
        + FN_CONTROL_ROUTE_TABLES + ", " + FN_SPARSE_ARRAYS_ROUTE_TABLES + ", "
        + FN_ELEMENTWISE_ROUTE_TABLES + ", " + FN_ORTHOPOLY_ROUTE_TABLES + ", " + FN_SAMPLING_ROUTE_TABLES + ", "
        + FN_CONSTANTS_ROUTE_TABLES + ", " + FN_IO_ROUTE_TABLES + ", " + FN_PLOTS_ROUTE_TABLES + ", "
        + FN_SENSITIVITY_ROUTE_TABLES + ", "
        + FN_F2B_ROUTE_TABLES + ", " + FN_F3A_ROUTE_TABLES + ", " + FN_TRIDIAG_ROUTE_TABLES
        + ", " + FN_EIG_GENERAL_ROUTE_TABLES
        + ", " + FN_LINALG_MATRIX_ROUTE_TABLES
        + ", " + FN_FFT_ROUTE_TABLES + ", " + FN_SPECIAL_LSE_ROUTE_TABLES + ", " + FN_ARRAY_CUM_ROUTE_TABLES + ", "
        + FN_SPECIAL_ELEM_ROUTE_TABLES + ", "
        + FN_F3B_ROUTE_TABLES + ", " + FN_F4_ROUTE_TABLES + ", " + FN_IMAGE_ROUTE_TABLES + ", " + FN_ASTRO_ROUTE_TABLES
        + ", " + FN_OPTIMIZE_ROUTE_TABLES + ", " + FN_INTEGRATE_ROUTE_TABLES + ", " + FN_MCRISK_ROUTE_TABLES + ", " + FN_F5_ROUTE_TABLES + ", "
        + CONF_FN_ABI + ", " + FN_F6C_ROUTE_TABLES + ", " + RS_FN_ABI + ", " + FN_F6B_ROUTE_TABLES + ", " + FN_GRAPH_ROUTE_TABLES + ", " + FN_F7_ROUTE_TABLES + ", " + FN_CLUSTER_ROUTE_TABLES + ", " + FN_HIERARCHY_ROUTE_TABLES + ", " + FN_F8_ROUTE_TABLES
        + ", " + FN_SPARSE_DIRECT_ROUTE_TABLES
        + ", " + FN_SPARSE_LINALG_ROUTE_TABLES +", " + FN_LINEAR_MODEL_ROUTE_TABLES
        + ", " + FN_P3NLME_ROUTE_TABLES + ", " + FN_NEW_SIGNAL_ROUTE_TABLES + ", " + FN_FILTERS_ROUTE_TABLES
        + ", " + FN_NEW_CSP_ROUTE_TABLES + ", " + FN_COVARIANCE_ROUTE_TABLES + ", "
        + FN_NEW_FINANCE_ROUTE_TABLES +", " + FN_DISTANCE_ROUTE_TABLES + ", " + FN_BIOMED_ROUTE_TABLES + ", " + FN_NN1_ROUTE_TABLES + ", "
        + FN_NN2B_ROUTE_TABLES + ", " + FN_LM1_ROUTE_TABLES + ", " + FN_TEXTFEAT_ROUTE_TABLES + ", " + FN_LM3_ROUTE_TABLES + ", " + FN_LM2B_ROUTE_TABLES + ", " + FN_CUSTOM_EVIDENCE_ROUTE_TABLES
        + ", " + FN_MISC_B_ROUTE_TABLES
        + ", " + FN_MISCA_ROUTE_TABLES + ", " + FN_DEVICES_ROUTE_TABLES + ", "
        + FN_P1C_ROUTE_TABLES + ", " + FN_RECIPE_ROUTE_TABLES + ", " + FN_MEDIMAGE_ROUTE_TABLES + ", "
        + FN_H5AD_ROUTE_TABLES + ", " + FN_SINGLE_CELL_ROUTE_TABLES + ", " + FN_VERIFY_COMMANDS_ROUTE_TABLES + ", "
        + FN_SPECIAL_ROUTE_TABLES + ", " + FN_LINEXT_ROUTE_TABLES + ", " + FN_DATASETS_ROUTE_TABLES + ", "
        + FN_OPTIMIZE_SEARCH_ROUTE_TABLES + ", " + FN_INTERPOLATE_ROUTE_TABLES + ", " + FN_OPERATORS_ROUTE_TABLES
        + ", " + FN_MULTIGRID_ROUTE_TABLES + ", " + FN_CATALOG_ROUTE_TABLES + ", " + FN_INTERPOLATIVE_ROUTE_TABLES
        + ", " + FN_FEM_ROUTE_TABLES + ", " + FN_CVXLAYERS_ROUTE_TABLES
        + ", " + FN_DMD_ROUTE_TABLES + ", " + FN_CDE_ROUTE_TABLES + ", " + FN_MECHANICS_ROUTE_TABLES
        + ", " + FN_SINDY_ROUTE_TABLES + ", " + FN_VI_ROUTE_TABLES
        + ", " + FN_MANIFOLDOPT_ROUTE_TABLES + ", " + FN_OT_ROUTE_TABLES
        + ", " + FN_TENSOR_ROUTE_TABLES + ", " + FN_TSML_ROUTE_TABLES
        + ", " + FN_CAUSALX_ROUTE_TABLES + ", " + FN_RECSYS_ROUTE_TABLES
        + ", " + FN_STREAMING_ROUTE_TABLES + ", " + FN_BANDITS_ROUTE_TABLES
        + ", " + FN_MOL_ROUTE_TABLES + ", " + FN_COUPLING_ROUTE_TABLES)
