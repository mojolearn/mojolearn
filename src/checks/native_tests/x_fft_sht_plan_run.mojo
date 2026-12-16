# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The spherical transforms' construction and call words without Python (typed-core L6b): the size defaults
(torch_harmonics' `lmax or nlat`, `nlat - 1` on Lobatto, `mmax or nlon // 2 + 1`), the refusals with their
wording, the class names, the operation codes, the forward scale and the output shape
(x_fft/fft_door_plan.mojo; bindings/x_fft_door.mojo calls the same functions). Independent fixtures run across
the host's cores; the transforms themselves are checked by oracle_sht.mojo and x_fft_check.mojo.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from x_fft.fft_plan import FFT_OP_SHT_FORWARD, FFT_OP_SHT_INVERSE, FFT_OP_VSHT_FORWARD, FFT_OP_VSHT_INVERSE
from x_fft.sht_plan import SHT_GRID_EQUIANGULAR, SHT_GRID_LEGENDRE_GAUSS, SHT_GRID_LOBATTO
from x_fft.fft_door_plan import (
    fft_sht_extent_admit, fft_sht_sizes, fft_sht_table_admit, fft_sht_name, fft_sht_op, fft_sht_scale,
    fft_sht_output_shape,
)

comptime X_FFT_SHT_PLAN_FIXTURES = 3


def fixture(unit: Int) raises:
    if unit == 0:
        var s = fft_sht_sizes(8, 16, 0, 0, SHT_GRID_LEGENDRE_GAUSS)
        require(s.lmax == 8 and s.mmax == 9, "defaults")
        s = fft_sht_sizes(8, 16, 0, 0, SHT_GRID_LOBATTO)
        require(s.lmax == 7, "Lobatto lmax default")
        s = fft_sht_sizes(8, 16, 4, 3, SHT_GRID_EQUIANGULAR)
        require(s.lmax == 4 and s.mmax == 3, "given sizes kept")
        try:
            _ = fft_sht_sizes(8, 16, 4, 10, SHT_GRID_EQUIANGULAR)
            raise Error("accepted")
        except e:
            require(String(e) == "ValueError: mojolearn.fft: mmax must be between 1 and nlon // 2 + 1 = 9, got 10",
                    "mmax refusal wording")
        try:
            fft_sht_extent_admit(0, 4)
            raise Error("accepted")
        except e:
            require(String(e) == "ValueError: mojolearn.fft: nlat and nlon must be positive, got 0 and 4",
                    "extent refusal wording")
    elif unit == 1:
        fft_sht_table_admit(SHT_GRID_LEGENDRE_GAUSS, 1, False, 1, 1)
        try:
            fft_sht_table_admit(SHT_GRID_LOBATTO, 1, False, 1, 1)
            raise Error("accepted")
        except e:
            require(String(e) == "ValueError: mojolearn.fft: an equiangular or Lobatto grid needs at least 2 latitudes",
                    "grid refusal wording")
        try:
            fft_sht_table_admit(SHT_GRID_LEGENDRE_GAUSS, 1024, True, 1024, 513)
            raise Error("accepted")
        except e:
            require(String(e).startswith("ValueError: mojolearn.fft: the transform's table"), "table bound")
    else:
        require(fft_sht_name(False, False) == "RealSHT" and fft_sht_name(True, True) == "InverseRealVectorSHT", "names")
        require(fft_sht_op(False, False) == FFT_OP_SHT_FORWARD and fft_sht_op(True, False) == FFT_OP_SHT_INVERSE
                and fft_sht_op(False, True) == FFT_OP_VSHT_FORWARD and fft_sht_op(True, True) == FFT_OP_VSHT_INVERSE,
                "operation codes")
        require(fft_sht_scale(True, 16) == Float32(1), "inverse scale")
        require(fft_sht_scale(False, 16) == Float32(Float64(6.283185307179586) / Float64(16)), "forward scale")
        var lead: List[Int] = [3]
        var shape = fft_sht_output_shape(lead, True, False, 8, 16, 8, 9)
        require(len(shape) == 4 and shape[0] == 3 and shape[1] == 2 and shape[2] == 8 and shape[3] == 9, "forward shape")
        shape = fft_sht_output_shape(lead, False, True, 8, 16, 8, 9)
        require(len(shape) == 3 and shape[1] == 8 and shape[2] == 16, "inverse shape")


def test_fixtures() raises:
    check_cases("fixture", X_FFT_SHT_PLAN_FIXTURES, fixture)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
