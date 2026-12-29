# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE MATERN COVARIANCE AT A GENERAL nu, ONE CELL: the Gaussian process kernel (gaussian_process/gp_leaf_cells.mojo, where
it stood until lane w1099) and the variogram model 'matern' (geostat/items.mojo), on every device and the host column.

At z = sqrt(2 nu) d it is k = 2^(1-nu) / Gamma(nu) z^nu K_nu(z) (core/special_bessel.mojo). From the pair (Q, P) at
mu = nu - round(nu), with steps = round(nu):
    steps >= 2   A_0 = P, A_1 = P + z^2 Q / (2 (mu + 1)), A_{j+1} = A_j + z^2 A_{j-1} / (4 p (p - 1)), p = mu + 1 + j;
                 k = A_{steps-1}: at mu = -1/2 these are the closed forms' 1, 1 + z, 1 + z + z^2 / 3, ... times exp(-z)
    steps == 1   k = P
    steps == 0   (nu < 1/2) the pair at mu = -nu, k = 2 Gamma(1-nu) / Gamma(nu) (z/2)^(2 nu) Q
and W = z^2 A_{steps-2} / (2 (nu - 1)), z^2 Q or the last form with P for Q, what the derivative in a length scale reads.

WHAT nu FIXES (`GPMaternNu`) is made on the host in float64, once per launch, where a launch carries it
(`gp_matern_nu_words`), or beside the cell in float32 from nu alone (`matern_nu_words_f32`), where only nu's word
reaches the kernel: a dozen multiply-adds before a series or fraction of several times that.

Nothing here imports a GPU module."""
from std.math import floor, sqrt
from checks.numerics import (
    ftz, identical_div, identical_exp, identical_log, identical_mul, identical_mul64, identical_mul_add, identical_sqrt,
)
from core.special_bessel import BesselKOrder, bessel_k_order, bessel_k_pair, rgamma1p_parts

#: the largest nu served beside infinity (scikit-learn's own form is NaN past 171, where Gamma(nu) overflows)
comptime GP_NU_MAX = Float32(1000.0)
#: past this z every nu up to GP_NU_MAX gives a covariance of 0 in float32
comptime _Z_FAR = Float32(10000.0)
#: below this z every nu >= 1/2 gives exactly 1
comptime _Z_NEAR = Float32(1.0e-9)
#: past 2^60 an A_j is taken e^32 down and the decay still owed with it: 32 comes off that exponent exactly, and one
#: step's growth (at most z^2 / 3) is far below e^32, so one rescale a step is enough
comptime _RESCALE_AT = Float32(1.152921504606847e18)
comptime _RESCALE_BY = Float32(1.2664165549094176e-14)  # e^-32
comptime _RESCALE_LOG = Float32(32.0)


@fieldwise_init
struct GPMaternNu(ImplicitlyCopyable, Movable):
    """What nu fixes of the general Matern (`gp_matern_nu_words`)."""
    var nu: Float32
    var steps: Int
    var root: Float32  # sqrt(2 nu)
    var lead: Float32  # 2 Gamma(1 - nu) / Gamma(nu) below nu = 1/2, else 0
    var order: BesselKOrder


def gp_matern_nu_words(nu: Float32) -> GPMaternNu:
    """Once per launch or row fan-out, on the host."""
    var wide = Float64(nu)
    var steps = Int(floor(wide + 0.5))
    var root = Float32(sqrt(wide + wide))
    if steps == 0:
        var parts = rgamma1p_parts(wide)
        var slope = identical_mul64(wide, parts[1])
        var lead = identical_mul64(wide + wide, parts[0] + slope) / (parts[0] - slope)
        return GPMaternNu(nu, 0, root, Float32(lead), bessel_k_order(-wide))
    return GPMaternNu(nu, steps, root, Float32(0.0), bessel_k_order(wide - Float64(steps)))


@always_inline
def matern_nu_words_f32(nu: Float32) -> GPMaternNu:
    """`gp_matern_nu_words` in float32, inside a kernel or a host cell, for a nu in (0, GP_NU_MAX]. The even and the odd part
    of 1 / Gamma(1 + mu)'s power series (Abramowitz and Stegun 6.1.34; core/d64_math.mojo `drgamma1p` holds the same
    coefficients) to mu^10, whose next terms are below float32's last place at |mu| = 1/2. nu less a whole number is
    exact."""
    var steps = Int(floor(ftz(nu + Float32(0.5))))
    var mu = -nu if steps == 0 else ftz(nu - Float32(steps))
    var z = ftz(identical_mul(mu, mu))
    var even = ftz(identical_mul_add(Float32(0.0001280502823882), z, Float32(-0.0011651675918591)))
    even = ftz(identical_mul_add(even, z, Float32(-0.0096219715278770)))
    even = ftz(identical_mul_add(even, z, Float32(0.1665386113822915)))
    even = ftz(identical_mul_add(even, z, Float32(-0.6558780715202538)))
    even = ftz(identical_mul_add(even, z, Float32(1.0)))
    var odd = ftz(identical_mul_add(Float32(-0.0000201348547807), z, Float32(-0.0002152416741149)))
    odd = ftz(identical_mul_add(odd, z, Float32(0.0072189432466630)))
    odd = ftz(identical_mul_add(odd, z, Float32(-0.0421977345555443)))
    odd = ftz(identical_mul_add(odd, z, Float32(-0.0420026350340952)))
    odd = ftz(identical_mul_add(odd, z, Float32(0.5772156649015329)))
    var plus = ftz(identical_div(Float32(1.0), ftz(identical_mul_add(mu, odd, even))))  # Gamma(1 + mu)
    var minus = ftz(identical_div(Float32(1.0), ftz(identical_mul_add(-mu, odd, even))))  # Gamma(1 - mu)
    var root = ftz(identical_sqrt(ftz(nu + nu)))
    var lead = Float32(0.0)
    if steps == 0:
        # mu = -nu: 2 nu Gamma(1 - nu) / Gamma(1 + nu)
        lead = ftz(identical_div(ftz(identical_mul(ftz(nu + nu), plus)), minus))
    return GPMaternNu(nu, steps, root, lead, BesselKOrder(mu, -odd, even, plus, minus))


@always_inline
def gp_matern_nu_cell(d2: Float32, m: GPMaternNu) -> SIMD[DType.float32, 2]:
    """(k, W) of the module note from the scaled squared distance; (1, 0) at a distance of 0."""
    return matern_nu_at(ftz(identical_sqrt(d2)), m)


@always_inline
def matern_nu_at(d: Float32, m: GPMaternNu) -> SIMD[DType.float32, 2]:
    """`gp_matern_nu_cell` from the scaled distance itself."""
    var z = ftz(identical_mul(d, m.root))
    if not (z > Float32(0.0)) or (m.steps > 0 and z < _Z_NEAR):
        return SIMD[DType.float32, 2](Float32(1.0), Float32(0.0))
    if z > _Z_FAR:
        return SIMD[DType.float32, 2](Float32(0.0), Float32(0.0))
    var pair = bessel_k_pair(z, m.order)
    var fall = pair[2]
    var k = pair[1]
    var w: Float32
    if m.steps == 0:
        var level = ftz(identical_log(ftz(identical_mul(Float32(0.5), z))))
        var lead = ftz(identical_mul(m.lead, ftz(identical_exp(ftz(identical_mul(ftz(m.nu + m.nu), level))))))
        k = ftz(identical_mul(lead, pair[0]))
        w = ftz(identical_mul(lead, pair[1]))
    else:
        var square = ftz(identical_mul(z, z))
        w = ftz(identical_mul(square, pair[0]))
        if m.steps > 1:
            var before = k
            var base = ftz(m.order.mu + Float32(1.0))
            k = ftz(k + ftz(identical_div(w, ftz(base + base))))
            for j in range(1, m.steps - 1):  # small-loop(the orders up to nu)
                var p = ftz(base + Float32(j))
                var under = ftz(identical_mul(ftz(identical_mul(Float32(4.0), p)), ftz(p - Float32(1.0))))
                var above = ftz(k + ftz(identical_div(ftz(identical_mul(square, before)), under)))
                before = k
                k = above
                if k > _RESCALE_AT:
                    k = ftz(identical_mul(k, _RESCALE_BY))
                    before = ftz(identical_mul(before, _RESCALE_BY))
                    fall = ftz(fall - _RESCALE_LOG)
            var last = ftz(identical_mul(Float32(2.0), ftz(m.nu - Float32(1.0))))
            w = ftz(identical_div(ftz(identical_mul(square, before)), last))
    var decay = ftz(identical_exp(-fall))
    return SIMD[DType.float32, 2](ftz(identical_mul(k, decay)), ftz(identical_mul(w, decay)))
