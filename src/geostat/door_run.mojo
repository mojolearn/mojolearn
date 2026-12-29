# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""RUN decisions of the geostat door (typed-core-L6 wave 2, 2026-12-04): every word code, value refusal, route,
cast, layout and copy loop that bindings/geostat_door.mojo made inline, as named functions of typed values (Int,
Bool, Float32/Float64, String, List, addresses). The door reads the Python arguments (UNPACK), calls these at the
same places in the same order, builds the request (geostat/run.mojo) and wraps the result (PACK). A second adapter
and the native/oracle checks call the same functions. Python-free (tools/python_free_dirs.sh).

Every function is the door's former expression unchanged: the same arithmetic on the same inputs (no value
changes), the same refusal text, the same order of refusals.
"""
from std.memory import bitcast
from geostat.items import (
    FP, gadd, gsub, gmul, gfma, gdiv, gsqrt, MODEL_NUGGET, MODEL_SPHERICAL, MODEL_EXPONENTIAL, MODEL_GAUSSIAN,
    MODEL_MATERN, MODEL_HOLE_EFFECT, MODEL_LINEAR, MODEL_POWER, NU_HALF, NU_THREE_HALVES, NU_FIVE_HALVES,
    unbounded_gamma,
)
from geostat.fit import (
    GEO_LOSS_LINEAR, GEO_LOSS_SOFT_L1, GEO_W_ONES, GEO_W_LOGISTIC, GEO_W_GIVEN, GEO_FIT_NO_LAG, GEO_FIT_NO_POSITIVE_LAG,
)
from geostat.run import standard_bin_count
from checks.numerics import identical_cos, identical_sin
from core.matern_nu import GP_NU_MAX

#: the kriging kinds of GEO_OP_KRIGE_INIT (bindings/mojolearn/_geostat_door.py spells the same)
comptime GEO_SIMPLE = 0
comptime GEO_ORDINARY = 1
comptime GEO_UNIVERSAL = 2

#: the drift terms of universal kriging that are available
comptime GEO_DRIFT_REGIONAL_LINEAR = 0
comptime GEO_DRIFT_SPECIFIED = 1
comptime GEO_DRIFT_POINT_LOG = 2
comptime GEO_DRIFT_EXTERNAL = 3


# ================================================================ shared


@always_inline
def _fp(address: Int) -> FP:
    return FP(unsafe_from_address=address)


def geo_refuse_if(cond: Bool, who: String, text: String) raises:
    """The family's refusal: ValueError naming the public call."""
    if cond:
        raise Error("ValueError: " + who + ": " + text)


@always_inline
def geo_f32(value: Float64) -> Float32:
    """The named conversion of a Python real (read as Float64 by UNPACK) to the family's float32 word."""
    return value.cast[DType.float32]()


def geo_words(address: Int, count: Int) -> List[Float32]:
    """A copy of `count` admitted float32 words (the inputs the requests read after the admitted array is gone)."""
    var p = _fp(address)
    var out_values = List[Float32](length=count, fill=Float32(0.0))
    for i in range(count):  # the words of a short admitted input
        out_values[i] = p.unsafe_load(i)
    return out_values^


def geo_list_head(values: List[Float32], count: Int) -> List[Float32]:
    """The first `count` words of `values` (the bins of the experimental variogram that hold pairs)."""
    var out_values = List[Float32](length=count, fill=Float32(0.0))
    for k in range(count):  # copies of the request's words
        out_values[k] = values[k]
    return out_values^


def geo_store_words(address: Int, values: List[Float32], count: Int):
    """`values[0:count]` into the float32 result buffer at `address` (PACK hands the buffer)."""
    var p = _fp(address)
    for i in range(count):  # the words of a short result
        p.unsafe_store(i, values[i])


def geo_pos_rows(address: Int, n: Int, d: Int) -> List[Float32]:
    """GSTools' `pos` (dim, n) admitted words as n x dim row-major words (d = 1: the one coordinate array)."""
    var p = _fp(address)
    var rows = List[Float32](length=n * d, fill=Float32(0.0))
    for f in range(d):  # (dim, n) -> (n, dim), a copy of the admitted words
        for i in range(n):
            rows[i * d + f] = p.unsafe_load(f * n + i)
    return rows^


def geo_coords_length(n: Int, len_f: Int, who: String) raises -> Int:
    """The common length of PyKrige's coordinate arrays: the first array's length, then each must match it."""
    if n < 0:
        return len_f
    if len_f != n:
        raise Error("ValueError: " + who + ": the coordinate arrays must have one length, got " + String(n)
                    + " and " + String(len_f))
    return n


def geo_interleave_axis(mut rows: List[Float32], f: Int, values: List[Float32], n: Int, d: Int):
    """Coordinate array `f` (n admitted words) into column f of the n x d rows."""
    var p = values.unsafe_ptr()
    for i in range(n):  # the coordinate arrays interleaved into rows
        rows[i * d + f] = p.unsafe_load(i)


def geo_model_kind(word: String, who: String) raises -> Int:
    """The variogram model word as its code; a custom model (a Python function) is refused in words."""
    if word == "nugget":
        return MODEL_NUGGET
    if word == "spherical":
        return MODEL_SPHERICAL
    if word == "exponential":
        return MODEL_EXPONENTIAL
    if word == "gaussian":
        return MODEL_GAUSSIAN
    if word == "matern":
        return MODEL_MATERN
    if word == "hole-effect":
        return MODEL_HOLE_EFFECT
    if word == "linear":
        return MODEL_LINEAR
    if word == "power":
        return MODEL_POWER
    if word == "custom":
        raise Error("ValueError: " + who + ": variogram_model 'custom' calls a Python function during the "
                    + "computation, which is not available. Use one of 'linear', 'power', 'spherical', 'exponential', "
                    + "'gaussian', 'matern', 'hole-effect' or 'nugget'")
    raise Error("ValueError: " + who + ": unknown variogram_model '" + word + "'; use 'linear', 'power', 'spherical', "
                + "'exponential', 'gaussian', 'matern', 'hole-effect' or 'nugget'")


def geo_model_word(kind: Int) -> String:
    """The word of a model without a covariance (a refusal names it)."""
    return String("linear") if kind == MODEL_LINEAR else String("power")


def geo_check_simple(kind: Int, who: String) raises:
    """Simple kriging has no constraint on its weights, so it needs the covariance 'linear' and 'power' do not have."""
    geo_refuse_if(kind >= MODEL_LINEAR, who, "variogram_model '" + geo_model_word(kind) + "' is unbounded and has no "
                  + "covariance, which simple kriging needs; use OrdinaryKriging, or a model with a sill")


def geo_eval_check_covariance(kind: Int, who: String) raises:
    geo_refuse_if(kind >= MODEL_LINEAR, who, "model '" + geo_model_word(kind) + "' is unbounded and has no covariance; "
                  + "use variogram")


def geo_intrinsic_code(kind: Int, theta: List[Float32], lags: List[Float32]) -> Int:
    """The `nu` word of a 'linear' or 'power' system: the float32 bits of the constant c > 0 of geostat/items.mojo's
    k(x, y), the semivariance at the mean distance of the farthest pairs (the last experimental lag), 1 where that is
    not above 0. Called once per fitted state."""
    var c = Float32(0.0)
    if len(lags) > 0:
        c = unbounded_gamma(kind, theta[0], theta[1], lags[len(lags) - 1])
    if not (c > Float32(0.0)):
        c = Float32(1.0)
    return Int(bitcast[DType.uint32](c))


def geo_nu_code(nu: Float64, who: String) raises -> Int:
    """The Matern smoothness as its closed-form code, or as its own float32 bits (geostat/items.mojo `matern_rho`)."""
    var word = Float32(nu)
    if word == Float32(0.5):
        return NU_HALF
    if word == Float32(1.5):
        return NU_THREE_HALVES
    if word == Float32(2.5):
        return NU_FIVE_HALVES
    # (a nu below float32's smallest normal number is one the arithmetic flushes to 0)
    if not (word >= Float32(1.1754943508222875e-38)) or word > GP_NU_MAX:
        raise Error("ValueError: " + who + ": nu must be positive and at most 1000 (the 'gaussian' model is the limit as "
                    + "nu grows), got " + String(nu))
    return Int(bitcast[DType.uint32](word))


def geo_check_params(kind: Int, psill: Float32, rng: Float32, nugget: Float32, who: String) raises:
    if kind >= MODEL_LINEAR:  # psill: the slope or the scale; rng: the exponent of 'power', not read by 'linear'
        geo_refuse_if(not (psill >= Float32(0.0)) or not (nugget >= Float32(0.0)) or psill > Float32(3.0e38)
                      or nugget > Float32(3.0e38), who,
                      (String("the slope") if kind == MODEL_LINEAR else String("the scale"))
                      + " and the nugget must be finite and non-negative")
        geo_refuse_if(kind == MODEL_POWER and not (rng > Float32(0.0) and rng < Float32(2.0)), who,
                      "the exponent of 'power' must be above 0 and below 2")
        return
    geo_refuse_if(not (psill >= Float32(0.0)) or not (nugget >= Float32(0.0)), who,
                  "psill and nugget must be finite and non-negative")
    geo_refuse_if(kind != MODEL_NUGGET and not (rng > Float32(0.0)), who, "range must be positive")
    geo_refuse_if(psill > Float32(3.0e38) or rng > Float32(3.0e38) or nugget > Float32(3.0e38), who,
                  "psill, range and nugget must be finite")


def geo_fit_status_check(status: Int64, who: String) raises:
    """The fit's status word: a refusal in words (no lag bin with pairs, no positive lag)."""
    geo_refuse_if(status == Int64(GEO_FIT_NO_LAG), who, "no pair falls in a lag bin; give variogram_parameters")
    geo_refuse_if(status == Int64(GEO_FIT_NO_POSITIVE_LAG), who, "the variogram fit needs a lag above 0")


def geo_sill(kind: Int, theta: List[Float32]) -> Float64:
    """The fitted sill: psill + nugget; infinity for 'linear' and 'power', which have none."""
    if kind >= MODEL_LINEAR:
        return bitcast[DType.float64](UInt64(0x7FF0000000000000))
    return gadd(theta[0], theta[2]).cast[DType.float64]()


# ================================================================ standard_bins and vario_estimate


def geo_bins_check_max_dist(md: Float32, who: String) raises:
    geo_refuse_if(not (md > Float32(0.0)), who, "max_dist must be positive")


def geo_bins_check_bin_no(nb: Int, who: String) raises:
    geo_refuse_if(nb < 1, who, "bin_no must be at least 1")


@always_inline
def geo_bins_need_pos(max_dist: Float32, bin_no: Int) -> Bool:
    """The points are read when max_dist (< 0: not given) or bin_no (< 1: not given) comes from them."""
    return max_dist < Float32(0.0) or bin_no < 1


@always_inline
def geo_bin_count(bin_no: Int, n: Int) -> Int:
    """bin_no when given, else GSTools' Sturges rule over the pairs (geostat/run.mojo `standard_bin_count`)."""
    var nb = bin_no
    if nb < 1:
        nb = standard_bin_count(n)
    return nb


@always_inline
def geo_bins_points(n: Int, max_dist: Float32) -> Int:
    """The points the bins request reads: all of them when max_dist comes from their bounding box, else none."""
    return n if max_dist < Float32(0.0) else 0


def geo_vario_check_no_data(no_data: Float64, who: String) raises:
    geo_refuse_if(no_data == no_data, who, "no_data must be NaN; the field must be finite (a NaN is refused)")


def geo_vario_estimator(word: String) raises -> Int:
    """1 for Cressie-Hawkins, 0 for Matheron."""
    var cressie = 0
    if word == "cressie":
        cressie = 1
    elif word != "matheron":
        raise Error("ValueError: vario_estimate: estimator must be 'matheron' or 'cressie'")
    return cressie


def geo_vario_check_points(n: Int, who: String) raises:
    geo_refuse_if(n < 2, who, "pos must hold at least two points")


def geo_vario_check_field(count: Int, n: Int, who: String) raises:
    geo_refuse_if(count != n, who, "field has " + String(count) + " values for " + String(n) + " points")


def geo_vario_check_edges(edges: List[Float32], who: String) raises -> Int:
    """The bin count of `edges` (at least two edges, strictly increasing)."""
    var nb = len(edges) - 1
    geo_refuse_if(nb < 1, who, "bin_edges must hold at least two edges")
    for k in range(nb):
        geo_refuse_if(not (edges[k] < edges[k + 1]), who, "bin_edges must be strictly increasing")
    return nb


def geo_vario_check_angles_dim(d: Int, who: String) raises:
    geo_refuse_if(d != 2, who, "angles describe a direction in two dimensions; give direction vectors in "
                  + String(d))


def geo_vario_dirs_from_angles(address: Int, count: Int) -> List[Float32]:
    """The unit vectors (cos, sin) of `count` admitted angles."""
    var ap = _fp(address)
    var dirs = List[Float32](length=count * 2, fill=Float32(0.0))
    for g in range(count):
        dirs[g * 2] = identical_cos(ap.unsafe_load(g))
        dirs[g * 2 + 1] = identical_sin(ap.unsafe_load(g))
    return dirs^


@always_inline
def geo_vario_direction_count(ndim: Int, rows: Int) -> Int:
    return 1 if ndim <= 1 else rows


@always_inline
def geo_vario_direction_width(ndim: Int, rows: Int, cols: Int) -> Int:
    return rows if ndim <= 1 else cols


def geo_vario_dirs_normalised(address: Int, nd: Int, dw: Int, d: Int, who: String) raises -> List[Float32]:
    """The admitted direction vectors (nd x dw) as unit vectors; each must have d components and not be zero."""
    geo_refuse_if(dw != d, who, "each direction must have " + String(d) + " components")
    var dp = _fp(address)
    var dirs = List[Float32](length=nd * d, fill=Float32(0.0))
    for g in range(nd):
        var nrm2 = Float32(0.0)
        for f in range(d):
            var v = dp.unsafe_load(g * d + f)
            nrm2 = gfma(v, v, nrm2)
        geo_refuse_if(not (nrm2 > Float32(0.0)), who, "a direction vector must not be zero")
        var nrm = gsqrt(nrm2)
        for f in range(d):
            dirs[g * d + f] = gdiv(dp.unsafe_load(g * d + f), nrm)
    return dirs^


def geo_vario_check_tol(tol: Float32, who: String) raises:
    geo_refuse_if(not (tol > Float32(0.0)), who, "angles_tol must be positive")


@always_inline
def geo_vario_cos_tol(tol: Float32) -> Float32:
    return identical_cos(tol)


def geo_vario_bandwidth2(bw: Float32, who: String) raises -> Float32:
    """The squared bandwidth of a positive bandwidth."""
    geo_refuse_if(not (bw > Float32(0.0)), who, "bandwidth must be positive")
    return gmul(bw, bw)


def geo_bin_centers(edges: List[Float32], nb: Int) -> List[Float32]:
    """The bin centres: half the sum of each bin's edges."""
    var centers = List[Float32](length=nb, fill=Float32(0.0))
    for k in range(nb):
        centers[k] = gmul(Float32(0.5), gadd(edges[k], edges[k + 1]))
    return centers^


# ================================================================ VariogramModel


def geo_fit_loss(word: String, who: String) raises -> Int:
    var loss = GEO_LOSS_SOFT_L1
    if word == "linear":
        loss = GEO_LOSS_LINEAR
    elif word != "soft_l1":
        raise Error("ValueError: " + who + ": loss must be 'soft_l1' or 'linear'")
    return loss


def geo_fit_check_lengths(nl: Int, ns: Int, who: String) raises:
    geo_refuse_if(ns != nl, who, "lags and semivariance must have one length")
    geo_refuse_if(nl < 1, who, "lags must hold at least one value")


def geo_fit_weight_mode(given: Bool, weight: Bool, who: String) raises -> Int:
    """The fit's weights: given ones (refused beside weight=True), PyKrige's logistic weights, or ones."""
    if given:
        geo_refuse_if(weight, who, "give weights or weight=True, not both")
        return GEO_W_GIVEN
    if weight:
        return GEO_W_LOGISTIC
    return GEO_W_ONES


def geo_fit_check_weight_count(count: Int, nl: Int, who: String) raises:
    geo_refuse_if(count != nl, who, "weights must have one value per lag")


def geo_fit_check_weights(weights: List[Float32], who: String) raises:
    for i in range(len(weights)):
        geo_refuse_if(not (weights[i] >= Float32(0.0)), who, "weights must be non-negative")


def geo_eval_check_distances(address: Int, count: Int) raises:
    """The refusal of a negative distance, before any work."""
    var hp = _fp(address)
    for i in range(count):
        geo_refuse_if(hp.unsafe_load(i) < Float32(0.0), "VariogramModel", "distances must be non-negative")


# ================================================================ kriging construction


def geo_krige_check_aniso3(u: Int, value: Float64, who: String) raises:
    """The three-dimensional anisotropy parameters (scaling y, z; angles x, y, z) only at their defaults."""
    var want = Float64(1.0) if u < 2 else Float64(0.0)
    geo_refuse_if(value != want, who, "three-dimensional anisotropy is not available; transform the coordinates "
                  + "before kriging")


def geo_krige_check_points(n: Int, who: String) raises:
    geo_refuse_if(n < 2, who, "at least two data points are needed")


def geo_krige_check_values(count: Int, n: Int, who: String) raises:
    geo_refuse_if(count != n, who, "the values have " + String(count) + " entries for " + String(n) + " points")


@always_inline
def geo_aniso(scaling: Float32, angle: Float32) -> Bool:
    return not (scaling == Float32(1.0) and angle == Float32(0.0))


def geo_krige_check_aniso(d: Int, scaling: Float32, who: String) raises:
    geo_refuse_if(d != 2, who, "anisotropy is available in two dimensions only")
    geo_refuse_if(not (scaling > Float32(0.0)), who, "anisotropy_scaling must be positive")


def geo_krige_check_nlags(nlags: Int, who: String) raises:
    geo_refuse_if(nlags < 1, who, "nlags must be at least 1")


@always_inline
def geo_krige_weight_mode(weight: Bool) -> Int:
    return GEO_W_LOGISTIC if weight else GEO_W_ONES


@always_inline
def geo_krige_fits(given: Bool) -> Int:
    """1 when the constructor fits the model (no variogram_parameters given)."""
    return 0 if given else 1


def geo_vparams_check_keys(kind: Int, has_nugget: Bool, has_range: Bool, has_psill: Bool, has_sill: Bool,
                           who: String) raises:
    """PyKrige's dict `variogram_parameters`: 'nugget' for the pure nugget, else 'range', 'nugget' and one of
    'psill' and 'sill'."""
    if kind == MODEL_NUGGET:
        geo_refuse_if(not has_nugget, who, "variogram_parameters needs 'nugget'")
        return
    geo_refuse_if(not has_range or not has_nugget, who, "variogram_parameters needs 'range' and 'nugget'")
    geo_refuse_if(has_psill == has_sill, who, "variogram_parameters needs one of 'psill' and 'sill'")


def geo_vparams_check_unbounded_keys(kind: Int, has_scale: Bool, has_exponent: Bool, has_nugget: Bool,
                                     who: String) raises:
    """PyKrige's dict `variogram_parameters` of 'linear' ('slope', 'nugget') and 'power' ('scale', 'exponent',
    'nugget')."""
    if kind == MODEL_LINEAR:
        geo_refuse_if(not has_scale or not has_nugget, who, "variogram_parameters for 'linear' needs 'slope' and "
                      + "'nugget'")
        return
    geo_refuse_if(not has_scale or not has_exponent or not has_nugget, who, "variogram_parameters for 'power' needs "
                  + "'scale', 'exponent' and 'nugget'")


def geo_vparams_check_count(count: Int, kind: Int, who: String) raises:
    """PyKrige's list `variogram_parameters`: [nugget] for the pure nugget, [slope, nugget] for 'linear', [scale,
    exponent, nugget] for 'power', else [sill, range, nugget] (the full sill; and nu for 'matern')."""
    if kind == MODEL_NUGGET:
        geo_refuse_if(count != 1, who, "variogram_parameters for 'nugget' is [nugget]")
        return
    if kind == MODEL_LINEAR:
        geo_refuse_if(count != 2, who, "variogram_parameters for 'linear' is [slope, nugget]")
        return
    if kind == MODEL_POWER:
        geo_refuse_if(count != 3, who, "variogram_parameters for 'power' is [scale, exponent, nugget]")
        return
    geo_refuse_if(count != 3 and not (count == 4 and kind == MODEL_MATERN), who,
                  "variogram_parameters is [sill, range, nugget] (and nu for 'matern')")


@always_inline
def geo_psill_from_sill(sill: Float32, nugget: Float32) -> Float32:
    return gsub(sill, nugget)


def geo_drift_term(word: String, who: String) raises -> Int:
    """A universal kriging drift term as its code; 'functional', whose terms are Python functions, is refused in
    words."""
    if word == "regional_linear":
        return GEO_DRIFT_REGIONAL_LINEAR
    if word == "specified":
        return GEO_DRIFT_SPECIFIED
    if word == "point_log":
        return GEO_DRIFT_POINT_LOG
    if word == "external_Z":
        return GEO_DRIFT_EXTERNAL
    if word == "functional":
        raise Error("ValueError: " + who + ": drift term 'functional' calls Python functions during "
                    + "the computation, which is not available; give its values as a 'specified' drift")
    raise Error("ValueError: " + who + ": unknown drift term '" + word + "'")


def geo_check_drift_values(count: Int, n: Int, who: String) raises:
    geo_refuse_if(count != n, who, "each specified drift needs one value per data point")


@always_inline
def geo_drift_m(kind: Int, linear: Bool, n_spec: Int, d: Int) -> Int:
    """The drift columns: none for simple kriging, else the constant, d linear terms and the specified drifts."""
    if kind == GEO_SIMPLE:
        return 0
    var m = 1
    if linear:
        m += d
    return m + n_spec


@always_inline
def geo_drift_width(m: Int) -> Int:
    """The stored width of the drift rows (one column when there is no drift)."""
    return max(m, 1)


@always_inline
def geo_krige_uses_mean(kind: Int) -> Bool:
    """Simple kriging subtracts the given mean."""
    return kind == GEO_SIMPLE


@always_inline
def geo_krige_needs_prep(m: Int, kind: Int) -> Bool:
    """The drift rows or simple kriging's z - mean need a preparation request."""
    return m > 0 or kind == GEO_SIMPLE


def geo_spec_copy(mut words: List[Float32], s: Int, values: List[Float32], first: Int, n: Int):
    """Specified drift `s`'s admitted words (n of them, from values[first]) into row s of the stacked words."""
    var p = values.unsafe_ptr()
    for i in range(n):  # a copy of the admitted words
        words[s * n + i] = p.unsafe_load(first + i)


# ================================================================ kriging execute


def geo_exec_style(style: String, who: String) raises -> Bool:
    """True for style 'grid' and 'masked' (a grid with cells left out), False for 'points'; other words are refused."""
    geo_refuse_if(style != "grid" and style != "points" and style != "masked", who,
                  "style must be 'grid', 'points' or 'masked'")
    return style != "points"


def geo_mask_cells(mask: Span[Float64, MutUntrackedOrigin], shape: List[Int], lens: List[Int],
                   who: String) raises -> List[Bool]:
    """PyKrige's mask of a grid, one Bool a cell in the result's order (x fastest), True a cell left out: `shape` is the
    grid's (ny, nx) or (nz, ny, nx), or the whole of it reversed, read transposed. `mask` is the mask's float64 words in
    C order, 0 for False."""
    var d = len(lens)
    if len(shape) != d:
        raise Error("ValueError: " + who + (String(": Mask is not two-dimensional.") if d == 2
                                            else String(": Mask is not three-dimensional.")))
    var direct = True
    var turned = True
    var cells = 1
    for a in range(d):  # small-loop(the mask's axes)
        direct = direct and shape[a] == lens[d - 1 - a]
        turned = turned and shape[a] == lens[a]
        cells *= lens[a]
    if (not direct and not turned) or len(mask) != cells:
        raise Error("ValueError: " + who + ": Mask dimensions do not match specified grid dimensions.")
    var left_out = List[Bool](length=cells, fill=False)
    for t in range(cells):  # native input marshaling: one word a cell
        var at = t
        if not direct:
            at = 0
            var rest = t
            for f in range(d):  # small-loop(the axes, x first: the reversed mask's first axis)
                at = at * lens[f] + rest % lens[f]
                rest = rest // lens[f]
        left_out[t] = mask[at] != 0.0
    return left_out^


def geo_check_wells(rows: Int, cols: Int, who: String) raises:
    """`point_drift` is a row (x, y, strength) for each well."""
    geo_refuse_if(cols != 3 or rows < 1, who, "point_drift takes one row (x, y, strength) for each well, got shape ("
                  + String(rows) + ", " + String(cols) + ")")


def geo_check_axis(values: List[Float32], name: String, who: String) raises:
    """An axis of the external drift's grid: finite and increasing (an increasing axis is finite when its ends are)."""
    var n = len(values)
    if n > 0 and (values[0] - values[0] != Float32(0.0) or values[n - 1] - values[n - 1] != Float32(0.0)):
        raise Error("Input " + name + " contains NaN or infinity")
    for i in range(1, n):  # native input admission: one compare a grid line
        if values[i] != values[i]:
            raise Error("Input " + name + " contains NaN or infinity")
        if not (values[i - 1] < values[i]):
            raise Error("ValueError: " + who + ": " + name + " must be increasing")


def geo_check_outside(outside: List[Int32], who: String) raises:
    """The points an external drift's grid does not cover, refused in PyKrige's words."""
    for i in range(len(outside)):  # one compare a point (the words are made on the raise alone)
        if outside[i] != Int32(0):
            raise Error("ValueError: " + who + ": External drift array does not cover specified kriging domain.")


def geo_check_geographic(scaling: Float32, angle: Float32, who: String) raises:
    """coordinates_type 'geographic' is longitude and latitude without anisotropy (PyKrige drops one with a warning)."""
    geo_refuse_if(geo_aniso(scaling, angle), who, "anisotropy is not compatible with geographic coordinates; leave "
                  + "anisotropy_scaling 1 and anisotropy_angle 0")


def geo_check_stat_status(status: List[Int32], who: String) raises:
    """The status words of the statistics' systems (a point each)."""
    for i in range(len(status)):  # one compare a point (the words are made on the raise alone)
        if status[i] != Int32(0):
            raise Error("ValueError: " + who + ": enable_statistics: the kriging system of the points before point "
                        + String(i) + " is singular (coincident data points need a nugget or pseudo_inv=True)")


def geo_exec_check_backend(backend: String, who: String) raises:
    geo_refuse_if(backend != "vectorized" and backend != "loop" and backend != "C", who,
                  "backend must be 'vectorized', 'loop' or 'C'")


def geo_exec_check_axes(count: Int, d: Int, who: String) raises:
    geo_refuse_if(count != d, who, "give " + String(d) + " coordinate arrays of points")


def geo_exec_targets(lens: List[Int], d: Int, grid: Bool, who: String) raises -> Int:
    """The target count: the grid's cells, or the points (every array of one length); at least one."""
    var nt = 1
    if grid:
        for f in range(d):
            nt *= lens[f]
    else:
        nt = lens[0]
        for f in range(d):
            geo_refuse_if(lens[f] != nt, who, "the point arrays must have one length")
    geo_refuse_if(nt < 1, who, "there must be at least one point")
    return nt


@always_inline
def geo_exec_rank(d: Int, grid: Bool) -> Int:
    """The rank of the result: PyKrige's grid has one axis per coordinate (1 unless d is 2 or 3); points have one."""
    if grid:
        if d == 2:
            return 2
        if d == 3:
            return 3
    return 1


@always_inline
def geo_exec_dim(lens: List[Int], rank: Int, grid: Bool, nt: Int, at: Int) -> Int:
    """Axis `at` of the result shape: the grid in z, y, x order, or one value per point."""
    if grid:
        return lens[rank - 1 - at]
    return nt


def geo_target_rows(axes: List[List[Float32]], lens: List[Int], d: Int, nt: Int, grid: Bool) -> List[Float32]:
    """The target rows (grid: x fastest) from the admitted axes' words (the first d lists)."""
    var tg = List[Float32](length=nt * d, fill=Float32(0.0))
    for t in range(nt):
        var rest = t
        for f in range(d):
            var ix = rest % lens[f] if grid else t
            if grid:
                rest = rest // lens[f]
            tg[t * d + f] = axes[f].unsafe_ptr().unsafe_load(ix)
    return tg^


def geo_exec_check_spec_count(count: Int, n_spec: Int, who: String) raises:
    """count is -1 when no specified_drift_arrays were given."""
    geo_refuse_if(count != n_spec, who, "give one specified_drift_arrays entry per specified drift ("
                  + String(n_spec) + ")")


def geo_exec_check_spec_size(size: Int, nt: Int, who: String) raises:
    geo_refuse_if(size != nt, who, "each specified drift array needs one value per point")


@always_inline
def geo_exec_needs_prep(aniso: Bool, m: Int) -> Bool:
    return aniso or m > 0


def geo_exec_check_closest(k: Int, m: Int, n: Int, who: String) raises:
    geo_refuse_if(k < max(m + 1, 1) or k > n, who, "n_closest_points must be between " + String(max(m + 1, 1))
                  + " and the number of data points (" + String(n) + ")")


def geo_exec_check_local_status(status: List[Int32], nt: Int, who: String, indefinite: Bool = False) raises:
    """The status words of the targets' local systems (indefinite: the bordered systems of MODELS_PERIODIC)."""
    for t in range(nt):
        if status[t] != 0:
            if indefinite:
                raise Error("ValueError: " + who + ": the local system of point " + String(t) + " is singular "
                            + "(coincident data points need a nugget)")
            raise Error("ValueError: " + who + ": the local system of point " + String(t) + " is not positive "
                        + "definite (coincident data points need a nugget, or the drift terms are dependent "
                        + "among its neighbours)")


def geo_factor_rhs(mut dst: List[Float32], fm: List[Float32], z: List[Float32], n: Int, m: Int):
    """[F | z] (n rows of m + 1) from the kept drift rows (width max(m, 1)) and values: the words the solve
    overwrites."""
    var w1 = m + 1
    var grp = dst.unsafe_ptr()
    var fp_ = fm.unsafe_ptr()
    var zp = z.unsafe_ptr()
    for i in range(n):
        for a in range(m):
            grp.unsafe_store(i * w1 + a, fp_.unsafe_load(i * max(m, 1) + a))
        grp.unsafe_store(i * w1 + m, zp.unsafe_load(i))


def geo_exec_check_system(info: Float32, who: String) raises:
    """The LU solve's word for an indefinite model's bordered system: 0, or the step of its first zero pivot."""
    geo_refuse_if(info != Float32(0.0), who, "the kriging system is singular: coincident data points need a nugget, "
                  + "or the drift terms are linearly dependent at the data points")


def geo_exec_check_factor(info: Int64, who: String) raises:
    if info > 0:
        raise Error("ValueError: " + who + ": the covariance matrix of the data is not positive definite (order "
                    + String(info) + "): coincident data points need a nugget, or the model is numerically "
                    + "singular at this range (add a nugget)")
    if info < 0:
        raise Error("ValueError: " + who + ": the drift terms are linearly dependent at the data points")
