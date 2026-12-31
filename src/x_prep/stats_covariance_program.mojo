# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE STAGES OVER A COVARIANCE'S PARTS (lane w805, 2026-12-23; x_prep/stats_covariance.mojo THE PARTS), for the two entries that
read them: x_prep/stats_covariance_entry.mojo (Covariance.whiten, colorize, covariance) and x_prep/stats_vectors_entry.mojo
(multivariate_normal with a Covariance). Host code that writes a program's stage words; no data read but the four numbers of the
parts, no state."""
from core.d64_words import dv
from core.device_lent import is_lent_word, lent_address, lent_home
from core.fn_entry_kit import FnArray, fn_numbers
from x_prep.prep_encode_prog_run import EncProgram, enc_input
from x_prep.preprocessing_program import prep_program_stage
from x_prep.stats_covariance import (
    CV_CHOLESKY, CV_DIAGONAL, CV_EIGEN, CV_FORM, CV_FORMS, CV_LOG_PDET, CV_PRECISION, CV_RANK, CV_ROWS, CV_VALUES, CV_WITHIN,
    CVU_GRAM, CVU_IDENTITY, CVU_PRODUCT, CVU_SOLVE, CVU_SQUARE,
)
from x_prep.stats_vectors import SH_COVARIANCE, SH_MATRIX


struct CovarianceParts(Copyable, Movable):
    """The parts of one covariance as a call lends them: where they lie, n, the form, the numbers, whether the covariance itself
    is among them; `at`, their first word in a program, once `put`."""
    var address: Int
    var n: Int
    var form: Int
    var log_pdet: Float64
    var rank: Int
    var given: Bool
    var at: Int

    def __init__(out self, parts: FnArray) raises:
        """The parts, checked: their three axes, the form they name."""
        var rows = parts.dims[0] if len(parts.dims) == 3 else 0
        var n = parts.dims[2] if len(parts.dims) == 3 else 0
        var sound = n >= 1 and parts.dims[1] == 1 and (rows == 3 * n + CV_ROWS or rows == 4 * n + CV_ROWS)
        self.address = parts.address
        self.n = n
        self.form = -1
        self.log_pdet = 0.0
        self.rank = 0
        self.given = rows == 4 * n + CV_ROWS
        self.at = 0
        if sound:
            # (lane w1279) of parts that lie on the device these four numbers alone come to the host: they name the factor's form, which
            # decides what is staged. The schema's doc of `cov` says so, and the session's record counts the one download (audit w1303)
            var numbers = List[Float64]()
            if is_lent_word(parts.address):
                var at = lent_address(parts.address, 2 * parts.count()) + 24 * n * n
                for w in lent_home[DType.uint64](at, 4):  # small-loop(the four numbers)
                    numbers.append(dv(w))
            else:
                numbers = fn_numbers(parts.address + 24 * n * n, 4)
            for form in range(CV_FORMS):  # small-loop(the forms)
                if numbers[CV_FORM] == Float64(form):
                    self.form = form
            for rank in range(n + 1):  # small-loop(the dimensions)
                if numbers[CV_RANK] == Float64(rank):
                    self.rank = rank
            self.log_pdet = numbers[CV_LOG_PDET]
        if self.form < 0:
            raise Error("ValueError: the covariance's parts must be the array that Covariance.from_diagonal, from_precision, "
                        + "from_cholesky or from_eigendecomposition answers")

    def words(self) -> Int:
        """The parts' 32-bit words."""
        return 2 * self.n * ((4 if self.given else 3) * self.n + CV_ROWS)

    def put(mut self, mut prog: EncProgram, owner: Int):
        """The parts as the program's input `owner`."""
        self.at = enc_input(prog, self.words(), owner)

    def matrix(self, which: Int) -> Int:
        """The words of W (0), C (1) or N (2)."""
        return self.at + 2 * which * self.n * self.n

    def number(self, which: Int) -> Int:
        """The words of one of the four numbers."""
        return self.matrix(3) + 2 * which

    def singular(self) -> Bool:
        """Whether the form allows a singular covariance (SciPy's `_allow_singular`)."""
        return self.form == CV_DIAGONAL or self.form == CV_EIGEN


def covariance_whiten(mut prog: EncProgram, parts: CovarianceParts, x: Int, stride: Int, mean: Int, points: Int, dst: Int):
    """The points at `x` less the mean (-1: none), whitened, at `dst`."""
    var n = parts.n
    if parts.form == CV_CHOLESKY:
        prep_program_stage(prog.program, SH_COVARIANCE + CVU_SOLVE, points, x, stride, mean, parts.matrix(1), n, dst, 1)
        return
    prep_program_stage(prog.program, SH_COVARIANCE + CVU_PRODUCT, points * n, x, stride, mean, parts.matrix(0), n, dst,
                       1 if parts.form == CV_DIAGONAL else 0)


def covariance_colorize(mut prog: EncProgram, parts: CovarianceParts, x: Int, stride: Int, points: Int, dst: Int):
    """The points at `x`, colorized, at `dst`."""
    var n = parts.n
    if parts.form == CV_PRECISION:
        prep_program_stage(prog.program, SH_COVARIANCE + CVU_SOLVE, points, x, stride, -1, parts.matrix(0), n, dst, 0)
        return
    prep_program_stage(prog.program, SH_COVARIANCE + CVU_PRODUCT, points * n, x, stride, -1, parts.matrix(1), n, dst,
                       1 if parts.form == CV_DIAGONAL else 0)


def covariance_squares(mut prog: EncProgram, parts: CovarianceParts, x: Int, mean: Int, points: Int, dst: Int):
    """Each point's squared Mahalanobis distance at `dst`, infinite off the distribution's support."""
    var n = parts.n
    var white = prog.work(2 * points * n)
    covariance_whiten(prog, parts, x, n, mean, points, white)
    var off = 0
    if parts.singular():
        off = prog.work(2 * points * n)
        prep_program_stage(prog.program, SH_COVARIANCE + CVU_PRODUCT, points * n, x, n, mean, parts.matrix(2), n, off,
                           1 if parts.form == CV_DIAGONAL else 0)
    prep_program_stage(prog.program, SH_COVARIANCE + CVU_SQUARE, points, white, off, n, parts.number(CV_WITHIN), dst,
                       1 if parts.singular() else 0)


def covariance_matrix(mut prog: EncProgram, parts: CovarianceParts, dst: Int) -> Int:
    """The covariance itself: at `dst`, or where the parts hold it."""
    var n = parts.n
    var values = parts.matrix(3) + 2 * CV_VALUES * n
    if parts.given:
        return parts.matrix(3) + 2 * CV_ROWS * n
    if parts.form == CV_DIAGONAL:
        prep_program_stage(prog.program, SH_MATRIX, n * n, values, 1, n, dst)
        return dst
    var root = parts.matrix(1)
    if parts.form == CV_PRECISION:
        var unit = prog.work(2 * n * n)
        root = prog.work(2 * n * n)
        prep_program_stage(prog.program, SH_COVARIANCE + CVU_IDENTITY, n * n, n, unit)
        covariance_colorize(prog, parts, unit, n, n, root)
    prep_program_stage(prog.program, SH_COVARIANCE + CVU_GRAM, n * n, root, 1 if parts.form == CV_EIGEN else 0, n, dst,
                       parts.matrix(2), values)
    return dst
