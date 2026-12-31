# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""scipy.interpolate behind the C interface (lane w764): the entry table "mojolearn.interpolate.functions.v1"
(core/schema/functions/interpolate_functions.json), one entry a column: `interpolate_fn_entry_v1[False]` the CPU library's,
`[True]` a GPU library's, whose launches run on that GPU (interpolate/run.mojo). The request's layout is
interpolate/admit.mojo's; the functions are those of piece_entry.mojo, spline_entry.mojo, field_entry.mojo, triangle_entry.mojo,
rational_entry.mojo, alias_entry.mojo, curve_entry.mojo, surface_entry.mojo, tensor_entry.mojo and aaa_entry.mojo.

CARE: once per call. No state: a second binary compiling this file holds nothing."""
from core.fn_entry_kit import FnF64Ptr, FnIntPtr, FnResult
from core.fn_words import fn_word_int
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from interpolate.admit import INTERPOLATE_FN_ADDRESSES, INTERPOLATE_FN_FLOATS, INTERPOLATE_FN_INTS, IP_P, ip_pairs_axis
from interpolate.aaa_entry import fn_aaa_clean_up, fn_aaa_evaluate, fn_aaa_fit, fn_aaa_residues, fn_aaa_zeros
from interpolate.alias_entry import fn_rbf_legacy
from interpolate.curve_entry import fn_curve, fn_generate_knots, fn_make_splrep
from interpolate.field_entry import (
    fn_barycentric_add_xi, fn_barycentric_backward, fn_barycentric_weights, fn_griddata, fn_interpn, fn_lagrange, fn_pade,
    fn_polynomial, fn_rbf, fn_rbf_backward,
)
from interpolate.piece_entry import (
    FIT_AKIMA, FIT_HERMITE, FIT_PCHIP, fn_bernstein, fn_bpoly, fn_bpoly_from_derivatives, fn_ppoly_extend, fn_cubic_spline, fn_interp, fn_interp1d, fn_local_cubic,
    fn_pchip_interpolate, fn_piece_coefficients, fn_ppoly_integrate, fn_ppoly_roots, fn_ppoly_shift,
)
from interpolate.places import Widened, ip_second_list
from interpolate.rational_entry import fn_floater_hormann_weights
from interpolate.spline_entry import (
    fn_bspline, fn_bspline_basis_element, fn_bspline_from_power_basis, fn_spline_coeffs, fn_spline_knots,
    fn_spline_residual, fn_design_matrix, fn_insert, fn_make_interp_spline, fn_make_lsq_spline, fn_make_smoothing_spline,
    fn_ppoly_from_spline, fn_smooth, fn_spalde, fn_spline_coefficients, fn_spline_shift, fn_splev, fn_splint, fn_sproot,
)
from interpolate.surface_entry import (
    fn_bisplev, fn_bisplrep, fn_lsq_bivariate, fn_lsq_sphere, fn_rect_bivariate, fn_rect_sphere, fn_smooth_bivariate,
    fn_smooth_sphere, fn_surface_coeffs, fn_surface_derivative, fn_surface_integral, fn_surface_knots, fn_surface_residual,
    fn_surface_values,
)
from interpolate.tensor_entry import (
    fn_ndbspline, fn_ndbspline_derivative, fn_ndbspline_design_matrix, fn_ndbspline_fit, fn_ndppoly, fn_ndppoly_fit,
    fn_ndppoly_integrate, fn_ndppoly_integrate_1d, fn_ndppoly_shift,
)
from interpolate.triangle_entry import fn_corners, fn_scattered, fn_scattered_fit

comptime INTERPOLATE_FN_OPERATION_COUNT = 101
comptime INTERPOLATE_FN_OPERATIONS = "0 interp1d_values -;1 interp -;2 cubic_spline -;3 pchip_interpolator -;4 akima1d_interpolator -;5 cubic_hermite_spline -;6 pchip_interpolate -;7 bpoly -;8 ppoly_derivative -;9 ppoly_antiderivative -;10 ppoly_integrate -;11 ppoly_roots -;12 ppoly_from_bernstein_basis -;13 bpoly_from_power_basis -;14 ppoly_from_spline -;15 bspline -;16 splev -;17 splder -;18 splantider -;19 splint -;20 sproot -;21 spalde -;22 insert -;23 bspline_design_matrix -;24 make_interp_spline -;25 make_lsq_spline -;26 make_smoothing_spline -;27 splrep -;28 univariate_spline_fit -;29 interpolated_univariate_spline_fit -;30 lsq_univariate_spline_fit -;31 barycentric_interpolate -;32 krogh_interpolate -;33 lagrange -;34 pade -;35 interpn -;36 griddata -;37 nearest_nd_interpolator -;38 rbf_interpolator -;39 bpoly_derivative -;40 bpoly_antiderivative -;41 bpoly_integrate -;42 piece_coefficients -;43 spline_coefficients -;44 linear_nd_interpolator -;45 clough_tocher_2d_interpolator -;46 linear_nd_fit -;47 clough_tocher_2d_fit -;48 barycentric_weights -;49 barycentric_derivatives -;50 krogh_derivatives -;51 barycentric_add_xi -;52 ppoly_extend -;53 bpoly_extend -;54 bpoly_from_derivatives -;55 bspline_basis_element -;56 bspline_from_power_basis -;57 spline_knots -;58 spline_coeffs -;59 spline_residual -;60 floater_hormann_weights -;61 make_splrep -;62 rbf -;63 generate_knots -;64 make_splprep -;65 splprep -;66 bisplrep -;67 bisplev -;68 smooth_bivariate_spline_fit -;69 lsq_bivariate_spline_fit -;70 rect_bivariate_spline_fit -;71 bivariate_spline_evaluate -;72 bivariate_spline_derivative -;73 bivariate_spline_integral -;74 bivariate_spline_residual -;75 bivariate_spline_knots -;76 bivariate_spline_coeffs -;77 smooth_sphere_bivariate_spline_fit -;78 lsq_sphere_bivariate_spline_fit -;79 rect_sphere_bivariate_spline_fit -;80 sphere_bivariate_spline_evaluate -;81 sphere_bivariate_spline_residual -;82 ndbspline_fit -;83 ndbspline -;84 ndbspline_derivative -;85 ndbspline_design_matrix -;86 ndppoly_fit -;87 ndppoly -;88 ndppoly_derivative -;89 ndppoly_antiderivative -;90 ndppoly_integrate -;91 ndppoly_integrate_1d -;92 aaa_fit -;93 aaa_evaluate -;94 aaa_poles -;95 aaa_residues -;96 aaa_roots -;97 aaa_clean_up -;98 barycentric_interpolate_backward -;99 rbf_interpolator_backward -;100 linear_nd_weights -"


def _pieces[DEVICE: Bool](operation: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    if operation == 0:
        return fn_interp1d[DEVICE](a, q, f)
    if operation == 1:
        return fn_interp[DEVICE](a, q, f)
    if operation == 2:
        return fn_cubic_spline[DEVICE](a, q)
    if operation == 3:
        return fn_local_cubic[DEVICE](FIT_PCHIP, a, q)
    if operation == 4:
        return fn_local_cubic[DEVICE](FIT_AKIMA, a, q)
    if operation == 5:
        return fn_local_cubic[DEVICE](FIT_HERMITE, a, q)
    if operation == 6:
        return fn_pchip_interpolate[DEVICE](a, q)
    if operation == 7:
        return fn_bpoly[DEVICE](a, q)
    if operation == 8 or operation == 9:
        return fn_ppoly_shift[DEVICE](a, q, operation == 9)
    if operation == 10:
        return fn_ppoly_integrate[DEVICE](a, q, f)
    if operation == 11:
        return fn_ppoly_roots[DEVICE](a, q, f)
    return fn_bernstein[DEVICE](a, q, operation == 13)


def _splines[DEVICE: Bool](operation: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    if operation == 14:
        return fn_ppoly_from_spline[DEVICE](a, q)
    if operation == 15:
        return fn_bspline[DEVICE](a, q)
    if operation == 16:
        return fn_splev[DEVICE](a, q)
    if operation == 17 or operation == 18:
        return fn_spline_shift[DEVICE](a, q, operation == 18)
    if operation == 19:
        return fn_splint[DEVICE](a, q, f)
    if operation == 20:
        return fn_sproot[DEVICE](a, q)
    if operation == 21:
        return fn_spalde[DEVICE](a, q)
    if operation == 22:
        return fn_insert[DEVICE](a, q, f)
    if operation == 23:
        return fn_design_matrix[DEVICE](a, q)
    if operation == 24:
        return fn_make_interp_spline[DEVICE](a, q)
    if operation == 25:
        return fn_make_lsq_spline[DEVICE](a, q)
    if operation == 26:
        return fn_make_smoothing_spline[DEVICE](a, q, f)
    if operation == 27:
        return _fitted(fn_smooth[DEVICE](a, q, f, String("splrep")), q[unsafe_offset=IP_P + 6])
    if operation == 28:
        return fn_smooth[DEVICE](a, q, f, String("univariate_spline_fit"))
    if operation == 29:
        return fn_smooth[DEVICE](a, q, f, String("interpolated_univariate_spline_fit"), True)
    return fn_smooth[DEVICE](a, q, f, String("lsq_univariate_spline_fit"))


def _fields[DEVICE: Bool](operation: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    if operation == 31 or operation == 32:
        return fn_polynomial[DEVICE](operation == 32, a, q)
    if operation == 33:
        return fn_lagrange[DEVICE](a, q)
    if operation == 34:
        return fn_pade[DEVICE](a, q)
    if operation == 35:
        return fn_interpn[DEVICE](a, q, f)
    if operation == 36 or operation == 37:
        return fn_griddata[DEVICE](operation == 37, a, q, f)
    return fn_rbf[DEVICE](a, q, f)


def _objects[DEVICE: Bool](operation: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    """What the interpolator objects of the language packages call beside the functions above, and the surfaces through
    scattered points."""
    if operation == 39 or operation == 40:
        return fn_ppoly_shift[DEVICE](a, q, operation == 40, True)
    if operation == 41:
        return fn_ppoly_integrate[DEVICE](a, q, f, True)
    if operation == 42:
        return fn_piece_coefficients[DEVICE](a, q)
    if operation == 43:
        return fn_spline_coefficients[DEVICE](a, q)
    if operation == 44 or operation == 45:
        return fn_scattered[DEVICE](operation == 45, a, q, f)
    if operation == 46 or operation == 47:
        return fn_scattered_fit[DEVICE](operation == 47, a, q, f)
    if operation == 48:
        return fn_barycentric_weights[DEVICE](a, q)
    if operation == 49 or operation == 50:
        return fn_polynomial[DEVICE](operation == 50, a, q, True)
    if operation == 51:
        return fn_barycentric_add_xi[DEVICE](a, q)
    if operation == 52 or operation == 53:
        return fn_ppoly_extend[DEVICE](a, q, operation == 53)
    if operation == 54:
        return fn_bpoly_from_derivatives[DEVICE](a, q)
    if operation == 55:
        return fn_bspline_basis_element[DEVICE](a, q)
    if operation == 56:
        return fn_bspline_from_power_basis[DEVICE](a, q)
    if operation == 57:
        return fn_spline_knots[DEVICE](a, q)
    if operation == 58:
        return fn_spline_coeffs[DEVICE](a, q)
    if operation == 60:
        return fn_floater_hormann_weights[DEVICE](a, q)
    if operation == 61:
        return fn_make_splrep[DEVICE](a, q, f)
    if operation == 62:
        return fn_rbf_legacy[DEVICE](a, q, f)
    return fn_spline_residual[DEVICE](a, q)


def _fitted(var made: FnResult, full_output: Int) -> FnResult:
    """splrep's, splprep's and bisplrep's answer: its last field, the weighted sum of squared residuals, belongs to
    full_output (scipy answers the spline alone without it)."""
    if full_output == 0:
        _ = made.fields.pop()
    return made^


def _curves_and_surfaces[DEVICE: Bool](operation: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    """Smoothing on knots found one by one, and the bivariate splines (lane w806)."""
    if operation == 63:
        return fn_generate_knots[DEVICE](a, q, f)
    if operation == 64:
        return fn_curve[DEVICE](False, a, q, f)
    if operation == 65:
        return _fitted(fn_curve[DEVICE](True, a, q, f), q[unsafe_offset=IP_P + 8])
    if operation == 66:
        return _fitted(fn_bisplrep[DEVICE](a, q, f), q[unsafe_offset=IP_P + 12])
    if operation == 67:
        return fn_bisplev[DEVICE](a, q)
    if operation == 68:
        return fn_smooth_bivariate[DEVICE](a, q, f)
    if operation == 69:
        return fn_lsq_bivariate[DEVICE](a, q, f)
    if operation == 70:
        return fn_rect_bivariate[DEVICE](a, q, f)
    if operation == 71 or operation == 80:
        return fn_surface_values[DEVICE](operation == 80, a, q)
    if operation == 72:
        return fn_surface_derivative[DEVICE](a, q)
    if operation == 73:
        return fn_surface_integral[DEVICE](a, q, f)
    if operation == 74 or operation == 81:
        return fn_surface_residual[DEVICE](operation == 81, a, q)
    if operation == 75:
        return fn_surface_knots[DEVICE](a, q)
    if operation == 76:
        return fn_surface_coeffs[DEVICE](a, q)
    if operation == 77:
        return fn_smooth_sphere[DEVICE](a, q, f)
    if operation == 78:
        return fn_lsq_sphere[DEVICE](a, q, f)
    return fn_rect_sphere[DEVICE](a, q, f)


def _several_axes[DEVICE: Bool](operation: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    """Tensor products in several dimensions, and the AAA approximation (lane w806)."""
    if operation == 82:
        return fn_ndbspline_fit[DEVICE](a, q)
    if operation == 83:
        return fn_ndbspline[DEVICE](a, q)
    if operation == 84:
        return fn_ndbspline_derivative[DEVICE](a, q)
    if operation == 85:
        return fn_ndbspline_design_matrix[DEVICE](a, q)
    if operation == 86:
        return fn_ndppoly_fit[DEVICE](a, q)
    if operation == 87:
        return fn_ndppoly[DEVICE](a, q)
    if operation == 88 or operation == 89:
        return fn_ndppoly_shift[DEVICE](a, q, operation == 89)
    if operation == 90:
        return fn_ndppoly_integrate[DEVICE](a, q)
    if operation == 91:
        return fn_ndppoly_integrate_1d[DEVICE](a, q, f)
    if operation == 92:
        return fn_aaa_fit[DEVICE](a, q, f)
    if operation == 93:
        return fn_aaa_evaluate[DEVICE](a, q)
    if operation == 94 or operation == 96:
        return fn_aaa_zeros[DEVICE](operation == 96, a, q)
    if operation == 95:
        return fn_aaa_residues[DEVICE](a, q)
    if operation == 97:
        return fn_aaa_clean_up[DEVICE](a, q, f)
    # what a gradient through an interpolant takes (lane w992)
    if operation == 98:
        return fn_barycentric_backward[DEVICE](a, q)
    if operation == 99:
        return fn_rbf_backward[DEVICE](a, q, f)
    return fn_corners[DEVICE](a, q, f)


def interpolate_fn_entry_v1[DEVICE: Bool](operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                                          result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.interpolate.functions.v1" on the column DEVICE names (module note)."""
    try:
        if (na != INTERPOLATE_FN_ADDRESSES or np != INTERPOLATE_FN_INTS or nf != INTERPOLATE_FN_FLOATS or not aa
                or not pp or not ff or not result):
            raise Error("RuntimeError: mojolearn interpolate entry: the request layout differs")
        if operation < 0 or operation >= INTERPOLATE_FN_OPERATION_COUNT:
            raise Error("RuntimeError: mojolearn interpolate entry: unknown operation " + String(operation))
        var given = FnIntPtr(unsafe_from_address=pp)
        # the request's ints, a union param's word read in either form the schema reader writes (core/fn_words.mojo)
        var words = List[Int](capacity=np)
        for k in range(np):  # small-loop(the request's ints, once a call)
            words.append(given[unsafe_offset=k] if k < IP_P else fn_word_int(given, k))
        # the request's addresses, where a lent float32 array was widened (`wide`) or a real array was made a complex one
        # beside others (`pairs`)
        var addresses = List[Int]()
        var pairs = List[List[Float64]]()
        var wide = Widened()
        comptime if DEVICE:
            wide.request(FnIntPtr(unsafe_from_address=aa), ip_second_list(operation), words, addresses)
        ip_pairs_axis(operation, FnIntPtr(unsafe_from_address=aa), words, addresses, pairs)
        var a = FnIntPtr(unsafe_from_address=aa if len(addresses) == 0 else Int(addresses.unsafe_ptr()))
        var q = FnIntPtr(unsafe_from_address=Int(words.unsafe_ptr()))
        var f = FnF64Ptr(unsafe_from_address=ff)
        var fields: FnResult
        if operation < 14:
            fields = _pieces[DEVICE](operation, a, q, f)
        elif operation < 31:
            fields = _splines[DEVICE](operation, a, q, f)
        elif operation < 39:
            fields = _fields[DEVICE](operation, a, q, f)
        elif operation < 63:
            fields = _objects[DEVICE](operation, a, q, f)
        elif operation < 82:
            fields = _curves_and_surfaces[DEVICE](operation, a, q, f)
        else:
            fields = _several_axes[DEVICE](operation, a, q, f)
        _ = len(words)  # read through q above, the next two through a
        _ = len(addresses)
        _ = len(pairs)
        wide.keep()
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = fields.mint()
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
