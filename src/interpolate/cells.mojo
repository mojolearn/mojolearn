# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ONE FUNCTION A LAUNCH RUNS (lane w764): `interp_cell`, unit u of the launch CELL (interpolate/words.mojo IC_*), called
by the kernel and by the host's tasks of interpolate/run.mojo. The bodies are interpolate/piece_cells.mojo (lines, cubic
slopes, pieces), interpolate/spline_fit_cells.mojo (B-splines), interpolate/field_cells.mojo (one polynomial, grids,
radial basis functions), interpolate/triangle_cells.mojo (triangles of scattered points), interpolate/facet_cells.mojo
(scattered points in any dimension), interpolate/tensor_cells.mojo (tensor products in several dimensions),
interpolate/curve_cells.mojo (smoothing on knots), interpolate/surface_cells.mojo (least-squares surfaces),
interpolate/norm_cells.mojo (the older Rbf's distances) and interpolate/aaa_cells.mojo (the AAA approximation). No
allocation, no state."""
from decomposition.structured_cells import StPtr
from interpolate.field_cells import (
    ic_bary, ic_bary_all, ic_bary_more, ic_bary_weight, ic_grid, ic_grid_pchip, ic_grid_spline, ic_newton, ic_newton_all,
    ic_newton_at, ic_newton_powers, ic_pade, ic_pade_row, ic_rational, ic_rational_back, ic_rbf_at, ic_rbf_frame, ic_rbf_row, ic_rbf_side, ic_within,
)
from interpolate.piece_cells import (
    ic_akima, ic_akima_scale, ic_axis, ic_bernstein, ic_bernstein_at, ic_bernstein_shift, ic_cubic_piece, ic_cubic_row, ic_cubic_side,
    ic_cubic_wrap, ic_extend, ic_hermite, ic_hermite_at, ic_hermite_ends, ic_join, ic_line, ic_pchip, ic_period,
    ic_period_ends, ic_piece_area, ic_piece_shift, ic_roots, ic_scan, ic_stack, ic_take,
)
from interpolate.spline_fit_cells import (
    ic_basis, ic_blossom, ic_bspline, ic_collocation, ic_gcv, ic_insert, ic_jump, ic_lines, ic_miss, ic_normal,
    ic_normal_join, ic_residual, ic_smooth_row, ic_smooth_value, ic_spline_piece, ic_spline_shift,
)
from interpolate.spline_solve_cells import (
    ic_design_row, ic_qr_chain, ic_qr_run, ic_qr_side, ic_qr_turn, ic_wrap_join, ic_wrap_row, ic_wrap_small,
)
from interpolate.facet_cells import ic_boxes, ic_curve, ic_facet, ic_spread
from interpolate.triangle_cells import (
    ic_beside, ic_clough, ic_face, ic_fan, ic_graph, ic_kept, ic_mix, ic_place, ic_ring, ic_same, ic_slope_move, ic_slope_row,
    ic_slope_sum, ic_slope_times, ic_snap,
)
from interpolate.aaa_cells import (
    ic_aaa_at, ic_aaa_error, ic_aaa_lay, ic_aaa_length, ic_aaa_mask, ic_aaa_once, ic_aaa_pair, ic_aaa_residue, ic_aaa_root,
    ic_aaa_seat, ic_aaa_sums, ic_aaa_turn, ic_aaa_worst,
)
from interpolate.back_cells import (
    ic_back_meet, ic_back_over, ic_back_share, ic_corner_slope, ic_corners, ic_member_key, ic_pull_at, ic_pull_run,
    ic_rbf_keep, ic_rbf_pull, ic_rbf_reach, ic_rbf_slope,
)
from interpolate.coordinate_cells import ic_narrow, ic_range, ic_range_part
from interpolate.curve_cells import ic_chord, ic_part, ic_ring_row, ic_ring_small, ic_site_miss, ic_site_rest
from interpolate.knot_cells import (
    ic_element, ic_ends_part, ic_filled, ic_gap_key, ic_knot_find, ic_knot_put, ic_knots, ic_sites_determine, ic_sites_heavy,
    ic_sites_most, ic_sites_own, ic_sites_reach,
)
from interpolate.norm_cells import ic_lay, ic_norm_at, ic_norm_dot, ic_norm_flag, ic_norm_log, ic_norm_row, ic_norm_sum
from interpolate.surface_cells import (
    ic_ball_add, ic_ball_band, ic_ball_grid, ic_ball_half, ic_ball_side, ic_grid_miss, ic_mean_part, ic_mean_rest, ic_patch_add, ic_patch_band, ic_patch_miss,
    ic_patch_rest, ic_patch_run, ic_patch_side, ic_patch_spread, ic_patch_table, ic_around, ic_grid_point,
    ic_pole_mean, ic_pole_part, ic_wave,
)
from interpolate.tensor_cells import ic_fold, ic_mass, ic_mass_row, ic_tensor, ic_tensor_piece, ic_tensor_row
from interpolate.words import (
    IC_AAA_MASK, IC_AAA_ONCE, IC_AAA_PAIR, IC_AAA_SEAT, IC_AAA_SUMS, IC_BACK_MEET, IC_BACK_OVER, IC_BACK_SHARE,
    IC_CLOUGH_SLOPE, IC_CORNER_SLOPE, IC_CORNERS, IC_MEMBER_KEY, IC_PULL_AT, IC_PULL_RUN, IC_RBF_KEEP, IC_RBF_PULL,
    IC_RBF_REACH, IC_RBF_SLOPE,
    IC_AAA_AT, IC_AAA_ERROR, IC_AAA_LAY, IC_AAA_LENGTH, IC_AAA_RESIDUE, IC_AAA_ROOT, IC_AAA_TURN, IC_AAA_WORST, IC_BALL_ADD,
    IC_BALL_BAND, IC_BALL_HALF, IC_BALL_SIDE, IC_FOLD, IC_GRID_MISS, IC_LAY, IC_MASS, IC_MASS_ROW, IC_NORM_AT, IC_NORM_DOT,
    IC_NORM_FLAG, IC_NORM_LOG, IC_NORM_ROW, IC_NORM_SUM, IC_PATCH_ADD, IC_PATCH_BAND, IC_PATCH_MISS, IC_PATCH_REST,
    IC_PATCH_RUN, IC_PATCH_SIDE, IC_PATCH_SPREAD, IC_PATCH_TABLE, IC_RING_ROW, IC_RING_SMALL, IC_SITE_MISS, IC_TENSOR,
    IC_BALL_GRID, IC_CHORD, IC_MEAN_PART, IC_MEAN_REST, IC_PART, IC_SITE_REST, IC_TENSOR_PIECE, IC_TENSOR_ROW,
    IC_BARY_ALL, IC_BARY_MORE, IC_BLOSSOM, IC_EXTEND, IC_HERMITE_ENDS, IC_JOIN, IC_MISS, IC_NEWTON_ALL, IC_RATIONAL, IC_WITHIN,
    IC_AXIS, IC_BERNSTEIN_SHIFT, IC_BESIDE, IC_CLOUGH, IC_FACE, IC_FACET, IC_FAN, IC_MIX, IC_PLACE, IC_RING, IC_SAME,
    IC_BOXES, IC_CURVE, IC_GRAPH, IC_KEPT, IC_SLOPE_MOVE, IC_SLOPE_ROW, IC_SLOPE_SUM, IC_SLOPE_TIMES, IC_SNAP, IC_SPREAD, IC_STACK,
    IC_AKIMA, IC_AKIMA_SCALE, IC_BARY, IC_BARY_WEIGHT, IC_BASIS, IC_BERNSTEIN, IC_BERNSTEIN_AT, IC_BSPLINE,
    IC_COLLOCATION, IC_CUBIC_PIECE, IC_CUBIC_ROW, IC_CUBIC_SIDE, IC_CUBIC_WRAP, IC_DESIGN_ROW, IC_GCV, IC_GRID, IC_GRID_PCHIP,
    IC_GRID_SPLINE, IC_HERMITE, IC_HERMITE_AT, IC_INSERT, IC_JUMP, IC_LINE, IC_LINES, IC_NEWTON, IC_NEWTON_AT,
    IC_NEWTON_POWERS, IC_NORMAL, IC_NORMAL_JOIN, IC_PCHIP, IC_PERIOD, IC_PERIOD_ENDS, IC_PIECE_AREA, IC_PIECE_SHIFT,
    IC_QR_CHAIN, IC_QR_RUN, IC_QR_SIDE, IC_QR_TURN, IC_RBF_AT, IC_RBF_FRAME, IC_RBF_ROW, IC_RBF_SIDE, IC_RESIDUAL,
    IC_NARROW, IC_RANGE, IC_RANGE_PART, IC_ROOTS, IC_SCAN, IC_SMOOTH_ROW, IC_SMOOTH_VALUE, IC_SPLINE_PIECE, IC_SPLINE_SHIFT, IC_TAKE, IC_WRAP_JOIN,
    IC_ELEMENT, IC_ENDS_PART, IC_FILLED, IC_GAP_KEY, IC_KNOT_FIND, IC_KNOT_PUT, IC_KNOTS, IC_PADE, IC_PADE_ROW, IC_RATIONAL_BACK,
    IC_SITES_DETERMINE, IC_SITES_HEAVY, IC_SITES_MOST, IC_SITES_OWN, IC_SITES_REACH, IC_WRAP_ROW, IC_WRAP_SMALL,
    IC_AROUND, IC_GRID_POINT, IC_POLE_MEAN, IC_POLE_PART, IC_WAVE, InterpArgs,
)
from x_decomp.cells import I32Ptr


@always_inline
def interp_cell[CELL: Int, LENT: Bool = False](u: Int, a: InterpArgs, w: StPtr, s: StPtr, y: StPtr, mp: I32Ptr, x: StPtr):
    """w the inputs, tables and answers, s a system's band, y its lines, mp places (interpolate/words.mojo). LENT: the rows of
    a B-spline cell are this unit's words x, for a degree that its frame does not hold; else x is not read."""
    comptime if CELL == IC_LINE:
        ic_line(u, a, w)
    elif CELL == IC_TAKE:
        ic_take(u, a, w, mp)
    elif CELL == IC_PCHIP:
        ic_pchip(u, a, w, y)
    elif CELL == IC_AKIMA_SCALE:
        ic_akima_scale(u, a, w)
    elif CELL == IC_AKIMA:
        ic_akima(u, a, w, y)
    elif CELL == IC_CUBIC_ROW:
        ic_cubic_row(u, a, w, s)
    elif CELL == IC_CUBIC_SIDE:
        ic_cubic_side(u, a, w, y)
    elif CELL == IC_CUBIC_WRAP:
        ic_cubic_wrap(u, a, w, y)
    elif CELL == IC_CUBIC_PIECE:
        ic_cubic_piece(u, a, w, y)
    elif CELL == IC_HERMITE:
        ic_hermite(u, a, w, y)
    elif CELL == IC_HERMITE_AT:
        ic_hermite_at(u, a, w, y)
    elif CELL == IC_PIECE_SHIFT:
        ic_piece_shift(u, a, w)
    elif CELL == IC_SCAN:
        ic_scan(u, a, w)
    elif CELL == IC_PIECE_AREA:
        ic_piece_area(u, a, w)
    elif CELL == IC_ROOTS:
        ic_roots(u, a, w)
    elif CELL == IC_BERNSTEIN:
        ic_bernstein(u, a, w)
    elif CELL == IC_BERNSTEIN_AT:
        ic_bernstein_at(u, a, w)
    elif CELL == IC_BSPLINE:
        ic_bspline[LENT](u, a, w, x)
    elif CELL == IC_COLLOCATION:
        ic_collocation[LENT](u, a, w, s, x)
    elif CELL == IC_LINES:
        ic_lines(u, a, w, y)
    elif CELL == IC_BASIS:
        ic_basis[LENT](u, a, w, x)
    elif CELL == IC_NORMAL:
        ic_normal(u, a, w)
    elif CELL == IC_NORMAL_JOIN:
        ic_normal_join(u, a, w, s, y)
    elif CELL == IC_JUMP:
        ic_jump[LENT](u, a, w, x)
    elif CELL == IC_RESIDUAL:
        ic_residual(u, a, w, y)
    elif CELL == IC_SPLINE_SHIFT:
        ic_spline_shift(u, a, w)
    elif CELL == IC_INSERT:
        ic_insert(u, a, w)
    elif CELL == IC_SPLINE_PIECE:
        ic_spline_piece[LENT](u, a, w, mp, x)
    elif CELL == IC_SMOOTH_ROW:
        ic_smooth_row(u, a, w, s, y)
    elif CELL == IC_SMOOTH_VALUE:
        ic_smooth_value(u, a, w, y)
    elif CELL == IC_GCV:
        ic_gcv(u, a, w)
    elif CELL == IC_BARY_WEIGHT:
        ic_bary_weight(u, a, w)
    elif CELL == IC_BARY:
        ic_bary(u, a, w)
    elif CELL == IC_NEWTON:
        ic_newton(u, a, w)
    elif CELL == IC_NEWTON_AT:
        ic_newton_at(u, a, w)
    elif CELL == IC_NEWTON_POWERS:
        ic_newton_powers(u, a, w)
    elif CELL == IC_GRID:
        ic_grid(u, a, w)
    elif CELL == IC_GRID_PCHIP:
        ic_grid_pchip(u, a, w)
    elif CELL == IC_GRID_SPLINE:
        ic_grid_spline(u, a, w)
    elif CELL == IC_RBF_FRAME:
        ic_rbf_frame(u, a, w, mp)
    elif CELL == IC_RBF_SIDE:
        ic_rbf_side(u, a, w, y, mp)
    elif CELL == IC_QR_RUN:
        ic_qr_run[LENT](u, a, w, x)
    elif CELL == IC_QR_SIDE:
        ic_qr_side[LENT](u, a, w, x)
    elif CELL == IC_QR_CHAIN:
        ic_qr_chain[LENT](a, w, s, x)
    elif CELL == IC_QR_TURN:
        ic_qr_turn(u, a, w, y)
    elif CELL == IC_WRAP_ROW:
        ic_wrap_row[LENT](u, a, w, s, y, x)
    elif CELL == IC_WRAP_SMALL:
        ic_wrap_small[LENT](u, a, w, s, y, x)
    elif CELL == IC_WRAP_JOIN:
        ic_wrap_join(u, a, w, y)
    elif CELL == IC_DESIGN_ROW:
        ic_design_row[LENT](u, a, w, x)
    elif CELL == IC_PERIOD:
        ic_period(u, a, w)
    elif CELL == IC_PERIOD_ENDS:
        ic_period_ends(u, a, w, mp)
    elif CELL == IC_BERNSTEIN_SHIFT:
        ic_bernstein_shift(u, a, w)
    elif CELL == IC_AXIS:
        ic_axis(u, a, w)
    elif CELL == IC_SNAP:
        ic_snap(u, a, w)
    elif CELL == IC_SAME:
        ic_same(u, a, w, mp)
    elif CELL == IC_RING:
        ic_ring(u, a, w, mp)
    elif CELL == IC_FACE:
        ic_face(u, a, w, mp)
    elif CELL == IC_FAN:
        ic_fan(u, a, w, mp)
    elif CELL == IC_BESIDE:
        ic_beside(u, a, w)
    elif CELL == IC_PLACE:
        ic_place(u, a, w)
    elif CELL == IC_MIX:
        ic_mix(u, a, w)
    elif CELL == IC_CLOUGH:
        ic_clough[False](u, a, w)
    elif CELL == IC_CLOUGH_SLOPE:
        ic_clough[True](u, a, w)
    elif CELL == IC_BACK_OVER:
        ic_back_over(u, a, w)
    elif CELL == IC_BACK_SHARE:
        ic_back_share(u, a, w)
    elif CELL == IC_BACK_MEET:
        ic_back_meet(u, a, w, y)
    elif CELL >= IC_RBF_SLOPE and CELL < IC_RBF_PULL:
        ic_rbf_slope[CELL - IC_RBF_SLOPE](u, a, w, y, mp)
    elif CELL >= IC_RBF_PULL and CELL < IC_RBF_REACH:
        ic_rbf_pull[CELL - IC_RBF_PULL](u, a, w)
    elif CELL >= IC_RBF_REACH and CELL < IC_RBF_KEEP:
        ic_rbf_reach[CELL - IC_RBF_REACH](u, a, w, y, mp)
    elif CELL == IC_RBF_KEEP:
        ic_rbf_keep(u, a, w, y)
    elif CELL == IC_MEMBER_KEY:
        ic_member_key(u, a, w, mp)
    elif CELL == IC_PULL_RUN:
        ic_pull_run(u, a, w, mp)
    elif CELL == IC_PULL_AT:
        ic_pull_at(u, a, w, mp)
    elif CELL == IC_CORNERS:
        ic_corners(u, a, w)
    elif CELL == IC_CORNER_SLOPE:
        ic_corner_slope(u, a, w)
    elif CELL == IC_SLOPE_ROW:
        ic_slope_row(u, a, w, mp)
    elif CELL == IC_SLOPE_TIMES:
        ic_slope_times(u, a, w, mp)
    elif CELL == IC_SLOPE_SUM:
        ic_slope_sum(u, a, w)
    elif CELL == IC_SLOPE_MOVE:
        ic_slope_move(u, a, w)
    elif CELL == IC_SPREAD:
        ic_spread(u, a, w)
    elif CELL == IC_FACET:
        ic_facet(u, a, w, mp)
    elif CELL == IC_CURVE:
        ic_curve(u, a, w)
    elif CELL == IC_BOXES:
        ic_boxes(u, a, w)
    elif CELL == IC_STACK:
        ic_stack(u, a, w)
    elif CELL == IC_KEPT:
        ic_kept(u, a, w)
    elif CELL == IC_GRAPH:
        ic_graph(u, a, w, mp)
    elif CELL == IC_BARY_ALL:
        ic_bary_all(u, a, w)
    elif CELL == IC_NEWTON_ALL:
        ic_newton_all(u, a, w)
    elif CELL == IC_BARY_MORE:
        ic_bary_more(u, a, w)
    elif CELL == IC_JOIN:
        ic_join(u, a, w)
    elif CELL == IC_EXTEND:
        ic_extend(u, a, w)
    elif CELL == IC_HERMITE_ENDS:
        ic_hermite_ends(u, a, w)
    elif CELL == IC_BLOSSOM:
        ic_blossom(u, a, w)
    elif CELL == IC_MISS:
        ic_miss(u, a, w)
    elif CELL == IC_RATIONAL:
        ic_rational(u, a, w)
    elif CELL == IC_WITHIN:
        ic_within(u, a, w, mp)
    elif CELL == IC_TENSOR:
        ic_tensor[LENT](u, a, w, x)
    elif CELL == IC_TENSOR_PIECE:
        ic_tensor_piece[LENT](u, a, w, x)
    elif CELL == IC_TENSOR_ROW:
        ic_tensor_row[LENT](u, a, w, x)
    elif CELL == IC_MASS:
        ic_mass(u, a, w)
    elif CELL == IC_MASS_ROW:
        ic_mass_row(u, a, w)
    elif CELL == IC_FOLD:
        ic_fold(u, a, w)
    elif CELL == IC_SITE_MISS:
        ic_site_miss(u, a, w)
    elif CELL == IC_RING_ROW:
        ic_ring_row(u, a, w, s, y)
    elif CELL == IC_RING_SMALL:
        ic_ring_small(u, a, w, s, y)
    elif CELL == IC_NORM_SUM:
        ic_norm_sum(u, a, w)
    elif CELL == IC_NORM_DOT:
        ic_norm_dot(u, a, w)
    elif CELL == IC_NORM_LOG:
        ic_norm_log(u, a, w)
    elif CELL == IC_NORM_FLAG:
        ic_norm_flag(u, a, w)
    elif CELL >= IC_NORM_ROW and CELL < IC_NORM_AT:
        ic_norm_row[CELL - IC_NORM_ROW](u, a, w, s)
    elif CELL >= IC_NORM_AT and CELL < IC_LAY:
        ic_norm_at[CELL - IC_NORM_AT](u, a, w, y)
    elif CELL == IC_LAY:
        ic_lay(u, a, w, s)
    elif CELL == IC_PATCH_TABLE:
        ic_patch_table(u, a, w)
    elif CELL == IC_PATCH_RUN:
        ic_patch_run(u, a, w, mp)
    elif CELL == IC_PATCH_SIDE:
        ic_patch_side(u, a, w, mp)
    elif CELL == IC_PATCH_BAND:
        ic_patch_band(u, a, w, s)
    elif CELL == IC_PATCH_REST:
        ic_patch_rest(u, a, w)
    elif CELL == IC_PATCH_MISS:
        ic_patch_miss(u, a, w)
    elif CELL == IC_PATCH_ADD:
        ic_patch_add(u, a, w, y)
    elif CELL == IC_PATCH_SPREAD:
        ic_patch_spread(u, a, w, mp)
    elif CELL == IC_BALL_HALF:
        ic_ball_half(u, a, w)
    elif CELL == IC_BALL_BAND:
        ic_ball_band(u, a, w, s)
    elif CELL == IC_BALL_SIDE:
        ic_ball_side(u, a, w, y)
    elif CELL == IC_BALL_ADD:
        ic_ball_add(u, a, w, y)
    elif CELL == IC_GRID_MISS:
        ic_grid_miss(u, a, w)
    elif CELL == IC_AAA_LAY:
        ic_aaa_lay(u, a, w)
    elif CELL == IC_AAA_TURN:
        ic_aaa_turn(u, a, w)
    elif CELL == IC_AAA_LENGTH:
        ic_aaa_length(u, a, w)
    elif CELL == IC_AAA_ERROR:
        ic_aaa_error(u, a, w)
    elif CELL == IC_AAA_WORST:
        ic_aaa_worst(u, a, w)
    elif CELL == IC_AAA_AT:
        ic_aaa_at(u, a, w)
    elif CELL == IC_AAA_ROOT:
        ic_aaa_root(u, a, w)
    elif CELL == IC_AAA_RESIDUE:
        ic_aaa_residue(u, a, w)
    elif CELL == IC_RANGE_PART:
        ic_range_part(u, a, w)
    elif CELL == IC_RANGE:
        ic_range(u, a, w)
    elif CELL == IC_NARROW:
        ic_narrow(u, a, w, mp)
    elif CELL == IC_SITE_REST:
        ic_site_rest(u, a, w)
    elif CELL == IC_CHORD:
        ic_chord(u, a, w)
    elif CELL == IC_PART:
        ic_part(u, a, w)
    elif CELL == IC_MEAN_PART:
        ic_mean_part(u, a, w)
    elif CELL == IC_MEAN_REST:
        ic_mean_rest(u, a, w)
    elif CELL == IC_BALL_GRID:
        ic_ball_grid(u, a, w)
    elif CELL == IC_AAA_PAIR:
        ic_aaa_pair(u, a, w)
    elif CELL == IC_AAA_ONCE:
        ic_aaa_once(u, a, w)
    elif CELL == IC_AAA_SUMS:
        ic_aaa_sums(u, a, w)
    elif CELL == IC_AAA_SEAT:
        ic_aaa_seat(u, a, w)
    elif CELL == IC_AAA_MASK:
        ic_aaa_mask(u, a, w)
    elif CELL == IC_KNOTS:
        ic_knots(u, a, w)
    elif CELL == IC_KNOT_FIND:
        ic_knot_find(u, a, w)
    elif CELL == IC_KNOT_PUT:
        ic_knot_put(u, a, w)
    elif CELL == IC_ELEMENT:
        ic_element(u, a, w)
    elif CELL == IC_ENDS_PART:
        ic_ends_part(u, a, w)
    elif CELL == IC_GAP_KEY:
        ic_gap_key(u, a, w)
    elif CELL == IC_SITES_HEAVY:
        ic_sites_heavy(u, a, w)
    elif CELL == IC_SITES_REACH:
        ic_sites_reach(u, a, w)
    elif CELL == IC_SITES_MOST:
        ic_sites_most(u, a, w)
    elif CELL == IC_POLE_MEAN:
        ic_pole_mean(u, a, w)
    elif CELL == IC_POLE_PART:
        ic_pole_part(u, a, w)
    elif CELL == IC_GRID_POINT:
        ic_grid_point(u, a, w)
    elif CELL == IC_WAVE:
        ic_wave(u, a, w)
    elif CELL == IC_AROUND:
        ic_around(u, a, w)
    elif CELL == IC_SITES_OWN:
        ic_sites_own(u, a, w)
    elif CELL == IC_SITES_DETERMINE:
        ic_sites_determine(u, a, w)
    elif CELL == IC_FILLED:
        ic_filled(u, a, w)
    elif CELL == IC_PADE_ROW:
        ic_pade_row(u, a, w, s, y)
    elif CELL == IC_PADE:
        ic_pade(u, a, w, y)
    elif CELL == IC_RATIONAL_BACK:
        ic_rational_back(u, a, w, mp)
    elif CELL >= IC_RBF_AT:
        ic_rbf_at[CELL - IC_RBF_AT](u, a, w, y, mp)
    else:
        ic_rbf_row[CELL - IC_RBF_ROW](u, a, w, s, mp)
