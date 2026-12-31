# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ADMISSION OF A SYSTEM'S MATRICES (lane w752, 2026-12-23), scipy.signal 1.18.1's: their shapes, which are read wherever the
arrays lie, and the numbers of one that a host step takes. The forms of a filter themselves, which stood here over lists of the
host's numbers, are signal/form_cells.mojo's steps (lane w1281), one body for the host and the device.

No state."""
from core.device_write import DEVICE_ARRAY_BIT
from core.fn_entry_kit import FN_C128, FnArray, fn_numbers, fn_shape_text

comptime BAD_COEFFICIENTS = "Badly conditioned filter coefficients (numerator): the results may be meaningless"


def matrix_shaped(x: FnArray, what: String, mut rows: Int, mut cols: Int) raises:
    """The rows and columns of a real array of a request as np.atleast_2d takes it, wherever it lies."""
    if x.rank() > 2:
        raise Error("ValueError: mojolearn.signal: " + what + " must be 2-D, got shape " + fn_shape_text(x.dims))
    if (x.dtype & ~DEVICE_ARRAY_BIT) == FN_C128:
        raise Error("TypeError: mojolearn.signal: " + what + " must be real")
    rows = x.dims[0] if x.rank() == 2 else 1
    cols = x.dims[x.rank() - 1] if x.rank() > 0 else 1


def matrix_given(x: FnArray, what: String, mut rows: Int, mut cols: Int) raises -> List[Float64]:
    """`matrix_shaped`, and the array's numbers."""
    matrix_shaped(x, what, rows, cols)
    return fn_numbers(x.address, x.count())


def states_shaped(ax: FnArray, bx: FnArray, cx: FnArray, dx: FnArray, mut n: Int, mut inputs: Int, mut outputs: Int) raises:
    """The sizes of a system given by four matrices, by their shapes alone, and scipy's abcd_normalize's refusals of them."""
    var n2 = 0
    matrix_shaped(ax, String("A"), n, n2)
    var br = 0
    matrix_shaped(bx, String("B"), br, inputs)
    var cc = 0
    matrix_shaped(cx, String("C"), outputs, cc)
    var dr = 0
    var dc = 0
    matrix_shaped(dx, String("D"), dr, dc)
    if n != n2 or br != n or cc != n or dr != outputs or dc != inputs:
        raise Error("ValueError: mojolearn.signal: A, B, C and D must be (n, n), (n, p), (q, n) and (q, p), got ("
            + String(n) + ", " + String(n2) + "), (" + String(br) + ", " + String(inputs) + "), (" + String(outputs) + ", "
            + String(cc) + ") and (" + String(dr) + ", " + String(dc) + ")")
