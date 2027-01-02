# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE REQUEST WORDS OF A SPARSE MATRIX FACTORED AGAIN AND AGAIN IN ONE STRUCTURE (decomposition/iteration_factor_run.mojo), a leaf:
words only, no imports, so the unit that asks (the implicit steps of a sparse differential equation: stiff/iteration_matrix.mojo) compiles none
of the sparse factorization.

The matrix is square, its structure given once as CSR offsets and columns on the host, each row's columns ascending; its values are
float64 words on the library's column, made there by the asker before every FACTOR."""

#: take a structure. addresses [the int32 offsets, the int32 columns] (host; read before this returns); ints [the order, the entries,
#: 1 for an incomplete factorization (sparse.linalg.spilu's defaults), 0 for a complete one] -> the handle
comptime ITER_OPEN = 0
#: factor the numbers. addresses [the float64 words of the entries, on the library's column]; ints [the handle] -> 1: singular, else 0.
#: Waits
comptime ITER_FACTOR = 1
#: dst = A^-1 src. addresses [src, dst: the order's float32 words each, on the library's column]; ints [the handle]. Enqueued
comptime ITER_SOLVE = 2
#: the handle's memory is let go. ints [the handle]
comptime ITER_CLOSE = 3
#: a second factorization beside an open one, of a matrix in the same structure, whose analysis it takes. ints [the handle of the open
#: one, which has factored numbers] -> the new handle
comptime ITER_BESIDE = 4
#: ITER_SOLVE between two vectors of float64 words: nothing is rounded between them and the factors' own words. Enqueued
comptime ITER_SOLVE_WIDE = 5
#: ITER_SOLVE of k vectors, each the order's words, one after another at src and at dst, on the one factorization. addresses [src, dst]; ints [the
#: handle, k]. Of a complete factorization. Enqueued, but for a wait where k is larger than any k before
comptime ITER_SOLVE_MANY = 6
comptime ITER_OPERATION_COUNT = 7
