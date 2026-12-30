# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ORDER OF A QUERY'S NEIGHBOURS, one compare for the last pass of the k-NN search on every GPU
(neighbors/estimator.mojo `knn_order_scan_kernel`) and on the host column (neighbors/knn_host_predict.mojo). A leaf."""


@always_inline
def pair_in_order(da: Float32, ia: UInt32, db: Float32, ib: UInt32) -> Bool:
    """Whether the neighbour (distance `da`, row `ia`) stands before (`db`, `ib`), or is it: ascending by distance, equal
    distances (-0.0 and +0.0 among them) by row. A DISTANCE THAT IS A NaN IS THE LAST, after +inf, several of them by row:
    the place the selectors' key gives it (core/sort_key_words.mojo `float_to_sortable`), and the place NumPy's sort and
    argpartition give one. Finite rows make one where a squared norm passes float32's range (inf + inf - inf). Before
    (lane w1142) every compare with it was false, so the insertion sort carried it to the first place: the nearest row.
    An ordered pair of numbers pays the first compare alone, as before."""
    if da < db:
        return True
    if da == db:
        return ia <= ib
    if da != da:
        return db != db and ia <= ib
    return db != db
