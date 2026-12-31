# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHICH POINTS A PROPHET FIT PLACES ITS CHANGEPOINTS AT (Prophet's np.linspace(0, hist - 1, n + 1), rounded half to even,
the first dropped), and the words of what the fit asks of its times: read by the host's own pass over them
(sequence/prophet_prep.mojo `prophet_changepoints`), by the pass over times that lie on the device (`prophet_days_there`
there) and by the fit that places the changepoints there (tsa/xseq_prophet_run.mojo). A leaf: no import, no state."""

#: the status word of a time column: a NaN, or times that fall
comptime PROPHET_DAYS_NAN = 1
comptime PROPHET_DAYS_FALL = 2


def _round_half_even(x: Float64) -> Int:
    var f = Int(x)  # x >= 0 here
    var d = x - Float64(f)
    if d > 0.5:
        return f + 1
    if d < 0.5:
        return f
    return f + (f & 1)


def prophet_changepoint_rows(hist: Int, n_cp: Int) -> List[Int64]:
    """The points of the `n_cp` changepoints placed in the first `hist` points, ascending. Once a fit."""
    var rows = List[Int64](capacity=max(n_cp, 1))
    var step = Float64(hist - 1) / Float64(max(n_cp, 1))
    for i in range(1, n_cp + 1):  # small-loop(the changepoints, model structure)
        rows.append(Int64(hist - 1 if i == n_cp else _round_half_even(Float64(i) * step)))
    return rows^
