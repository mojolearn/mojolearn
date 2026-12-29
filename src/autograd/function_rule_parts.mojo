# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""HOW A DERIVATIVE RULE NAMES A SPARSE MATRIX (lane w1106e, 2026-12-30; docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T4): the
numbers of the rules that read one, the name under which the layouts and shapes reach them (autograd/ops_api.mojo `_function_parts`)
and the JSON member that hands one, or its transpose, to a function a rule calls.

THE TRANSPOSE of a compressed matrix is the same three arrays read the other way (csr as csc), and of a coordinate one its rows and
columns exchanged: no array is made.

CARE: once per binding of a rule. State: none. Unsafe memory operations: none."""
from core.c_array_block import C_SPARSE_CSR, C_SPARSE_CSC, C_SPARSE_COO

#: the rules that read a sparse argument by its parts: sparse.linalg from 21600, sparse from 21650, sparse.csgraph from 21700
comptime SPARSE_FIRST = 21600
comptime SPARSE_MAKE_FIRST = 21650
comptime GRAPHS_FIRST = 21700
comptime SPARSE_LAST = 21749
#: portfolios, drug studies and marker genes (autograd/function_rules_studies.mojo), whose arrays are tensors
comptime STUDIES_FIRST = 21750
comptime STUDIES_LAST = 21759
#: the functions of one table each left of the other families (autograd/function_rules_rest.mojo)
comptime REST_FIRST = 21760
comptime REST_LAST = 21799

#: the named value that holds, for each sparse argument in order, its layout (C_SPARSE_*), its rows and its columns
comptime SPARSE_NUMBERS = "#sparse"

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
