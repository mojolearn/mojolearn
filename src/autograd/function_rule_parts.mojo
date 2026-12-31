# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""HOW A DERIVATIVE RULE NAMES A SPARSE MATRIX (lane w1106e, 2026-12-30; docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T4): the
numbers of the rules that read one, the name under which the layouts and shapes reach them (autograd/ops_api.mojo `_function_parts`)
and the JSON member that hands one, or its transpose, to a function a rule calls.

THE TRANSPOSE of a compressed matrix is the same three arrays read the other way (csr as csc), and of a coordinate one its rows and
columns exchanged: no array is made.

CARE: once per binding of a rule. State: none. Unsafe memory operations: none."""
from core.c_array_block import C_SPARSE_CSR, C_SPARSE_CSC, C_SPARSE_COO
from autograd.rule_door import RULE_SPARSE_NUMBERS

#: the rules that read a sparse argument by its parts: sparse.linalg from 21600, sparse from 21650, sparse.csgraph from 21700
comptime SPARSE_FIRST = 21600
comptime SPARSE_MAKE_FIRST = 21650
comptime GRAPHS_FIRST = 21700
comptime COLUMNS_FIRST = 21740  #: columns and rows of a matrix (x_prep/rules_sparsefuncs.mojo)
comptime SPARSE_LAST = 21749
#: portfolios (portfolio/rules_portfolio.mojo, this number), drug studies (pharmadev/rules_studies.mojo, the next) and marker
#: genes (x_prep/rules_marker_genes.mojo, the one after)
comptime STUDIES_FIRST = 21750
#: the rules that read a tensor given for a VALUE as an array of their own (autograd/rule_door.mojo RULE_T_VALUES): simulated
#: paths and prices (mcrisk/rules_paths.mojo)
comptime PATHS_FIRST = 21760
comptime FINDERS_FIRST = 21765  #: the finders of optimize that take a program (optimize/rules_finders.mojo)
#: chains' diagnostics (bayes/rules_chains.mojo, this number), the empirical variogram (geostat/rules_field_pairs.mojo), survival
#: (survival/rule_rows_survival.mojo), the calibration curve (metricsfn/rules_calibration.mojo), one number each; the graphical
#: lasso (covariance/rules_graphical_lasso.mojo, FITS_FIRST), the penalized paths (x_linear/rules_paths.mojo), the CVaR portfolios
#: (portfolio/rules_cvar.mojo), dose-response curves (pharmadev/rules_doses.mojo), one each; embeddings
#: (decomposition/rules_embeddings.mojo, EMBEDDINGS_FIRST), orbits (astro/rules_orbits.mojo), the quantile transform
#: (x_prep/rules_quantiles.mojo), an image's graph (image/rules_pixels.mojo), the overlap diagnostics
#: (causal/rules_overlap.mojo), the bandwidth (cluster/rules_bandwidth.mojo), one each; 21780 is image/rules_fields.mojo's,
#: 21781 the Gaussian filters' (image/rules_ndimage.mojo),
#: 21783 pde/rules_field_steps.mojo's
comptime RECORDS_FIRST = 21784
comptime FITS_FIRST = 21788
comptime EMBEDDINGS_FIRST = 21792

#: the named value that holds, for each sparse argument in order, its layout (C_SPARSE_*), its rows and its columns (lane
#: w1110: the word is the rule interface's, which the session writes it by: autograd/rule_door.mojo RULE_SPARSE_NUMBERS)
comptime SPARSE_NUMBERS = RULE_SPARSE_NUMBERS

#: the output number of a call that is linear in its last array (autograd/function_rule_state.mojo `RuleStatement.linear`)
comptime STATED_LINEAR = -7


def sparse_turned(layout: Int) -> Int:
    """The layout in which a matrix's own three arrays are its transpose (a coordinate matrix's rows and columns are exchanged by
    whoever names them)."""
    if layout == C_SPARSE_CSR:
        return C_SPARSE_CSC
    return C_SPARSE_CSR if layout == C_SPARSE_CSC else layout


def sparse_marker(layout: Int, rows: Int, cols: Int, first: Int) -> String:
    """A sparse argument whose values, minor indices and pointers (a coordinate matrix: values, columns, rows) are the inputs
    `first`, `first` + 1 and `first` + 2 of a rule's call (autograd/function_args.mojo)."""
    var words = String("{\"@sparse\": \"")
    var minor = String("indices")
    var major = String("indptr")
    if layout == C_SPARSE_COO:
        words += "coo"
        minor = String("col")
        major = String("row")
    else:
        words += "csr" if layout == C_SPARSE_CSR else "csc"
    words += String("\", \"data\": {\"@input\": ") + String(first) + "}, \"" + minor + "\": {\"@input\": " + String(first + 1)
    words += String("}, \"") + major + "\": {\"@input\": " + String(first + 2) + "}, \"shape\": [" + String(rows) + ", "
    return words + String(cols) + "]}"
