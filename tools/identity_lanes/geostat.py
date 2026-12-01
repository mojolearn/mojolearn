# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# THE GEOSTAT FAMILY'S LANES (release family `geostat`; lane nf-kriging, 2026-12-01).
#
# tools/identity_break.py executes this file in its own namespace after `functions` (fragments load in name order),
# so the `_functions_*` helpers defined there exist. Every lane here loads the geostat bindings
# (`_mojolearn_geostat_host`, and `_mojolearn_geostat` on a GPU) and nothing of another family's own, so a geostat
# change re-records only these lanes. The pair pass and the kriging systems have a GPU route (the same bodies as the
# host column): every lane records both sides, and the GPU column must equal the CPU column word for word.
# Fixtures are light: seeded, generated with IEEE adds and multiplies only (no platform transcendental), 240 data
# points and 300 targets at most; each code path is reached once.


def _geostat_fixture(n, tag):
    """n points in [0, 10) x [0, 8) rounded to thousandths, a value that is a smooth trend plus a hashed-stream term
    (IEEE adds and multiplies only, so every box gets the same input words), and a second covariate."""
    x = np.round(_hw((n,), tag + ":x", 0.0, 10.0).astype(np.float64), 3)
    y = np.round(_hw((n,), tag + ":y", 0.0, 8.0).astype(np.float64), 3)
    e = _hw((n,), tag + ":e", -0.5, 0.5).astype(np.float64)
    z = np.round(0.3 * x + 0.02 * (y * y) + e, 4)
    s = np.round(0.1 * x * y, 4)
    return x, y, z, s


def _geostat_digest(m, training=False):
    """`m.digest_` (and with `training` its `training_digest_`) as UTF-8 bytes (lane cov-nf-d, 2026-12-01): the
    fitted object's hash, the same text on both sides."""
    out = [np.frombuffer(str(m.digest_).encode("utf-8"), dtype=np.uint8)]
    if training:
        out.append(np.frombuffer(str(m.training_digest_).encode("utf-8"), dtype=np.uint8))
    return out


def _geostat_execute_kept(k, call):
    """`call(k)` (an `execute`), with `k.digest_` read before and after: a read-only call must not move it (the
    factorization cache the first global `execute` fills is not state). Returns the answers and the digest."""
    before = _geostat_digest(k)
    answer = call(k)
    after = _geostat_digest(k)
    if bytes(before[0]) != bytes(after[0]):
        raise RuntimeError(f"{type(k).__name__}.digest_ moved across a read-only execute")
    return list(answer) + before


@lane("fn-geostat-variogram")
def _(ml, X, yc, yr, Xh=None):
    """mojolearn.vario_estimate and standard_bins (lane nf-kriging, 2026-12-01; RECORD OWED): 240 points of
    `_geostat_fixture`; the isotropic Matheron estimate on the standard bins, Cressie-Hawkins on given edges with
    counts, two directions with a bandwidth, and angles; each part digests the centres, the semivariances and the
    counts. `standard_bins` runs on each side's column (BinsRequest: the bounding box and the edges are one body,
    a device kernel and the host loop; lane cov-nf-d), the `max_dist` part without points included."""
    x, y, z, _s = _geostat_fixture(240, "fn-geostat-variogram")
    pos = np.ascontiguousarray(np.stack([x, y]))
    edges = np.array([0.0, 0.75, 1.5, 2.5, 3.5, 5.0])
    dirs = np.array([[1.0, 0.0], [1.0, 1.0]])
    return _functions_resident(ml, "vario_estimate", lambda p: dict(
        bins=_functions_d(ml.standard_bins(pos), ml.standard_bins(max_dist=4.0, bin_no=5)),
        iso=_functions_d(*ml.vario_estimate(pos, z, return_counts=True)),
        cressie=_functions_d(*ml.vario_estimate(pos, z, edges, estimator="cressie", return_counts=True)),
        direction=_functions_d(*ml.vario_estimate(pos, z, edges, direction=dirs, bandwidth=1.0,
                                                  return_counts=True)),
        angles=_functions_d(*ml.vario_estimate(pos, z, edges, angles=np.array([0.0, 1.5707963]),
                                               angles_tol=0.3))), form="scalar")


@lane("fn-geostat-fit")
def _(ml, X, yc, yr, Xh=None):
    """mojolearn.VariogramModel (lane nf-kriging, 2026-12-01; RECORD OWED): the binned estimate of 240 points of
    `_geostat_fixture`, fitted by each model (soft_l1, linear, PyKrige's logistic weights, caller's weights); each
    part digests the parameters, the iterations and the model evaluated at fixed distances, and (lane cov-nf-d) the
    fitted model's `digest_` and `training_digest_`, which the evaluations must not move; `unfitted` evaluates a
    model from its constructor's parameters. The fit (one device thread of `k_fit`, or the host column) and the
    evaluations (one distance per device thread) run on each side's column from the same bodies (lane cov-nf-d)."""
    x, y, z, _s = _geostat_fixture(240, "fn-geostat-fit")
    pos = np.ascontiguousarray(np.stack([x, y]))
    edges = np.linspace(0.0, 6.0, 13)
    centers, gamma, counts = ml.vario_estimate(pos, z, edges, return_counts=True)
    h = np.array([0.0, 0.5, 1.0, 2.0, 4.0, 8.0])

    def parts(m):
        # digest_ and training_digest_ (lane cov-nf-d): read before and after the two read-only evaluations
        before = _geostat_digest(m, training=True)
        answers = [m.variogram_model_parameters_, int(m.n_iter_), bool(m.converged_), m.variogram(h),
                   m.covariance(h)]
        if [bytes(a) for a in _geostat_digest(m, training=True)] != [bytes(a) for a in before]:
            raise RuntimeError("VariogramModel.digest_ moved across variogram / covariance")
        return _functions_d(*answers, *before)

    def unfitted():
        # the constructor's parameters (no fit): `variogram` and `covariance` read `psill`, `range`, `nugget`
        m = ml.VariogramModel("spherical", psill=0.75, range=2.5, nugget=0.125)
        return _functions_d(m.variogram(h), m.covariance(h))

    return _functions_resident(ml, "VariogramModel", lambda p: dict(
        spherical=parts(ml.VariogramModel("spherical").fit(centers, gamma)),
        exponential=parts(ml.VariogramModel("exponential", loss="linear").fit(centers, gamma)),
        gaussian=parts(ml.VariogramModel("gaussian", weight=True).fit(centers, gamma)),
        matern=parts(ml.VariogramModel("matern", nu=2.5).fit(centers, gamma, weights=counts)),
        nugget=parts(ml.VariogramModel("nugget").fit(centers, gamma)),
        unfitted=unfitted()), form="scalar")


@lane("fn-geostat-kriging")
def _(ml, X, yc, yr, Xh=None):
    """The global kriging classes (lane nf-kriging, 2026-12-01; RECORD OWED): 200 points of `_geostat_fixture`;
    OrdinaryKriging with the fitted spherical model on a 20 x 15 grid, with given exponential parameters and
    anisotropy at points; SimpleKriging; UniversalKriging with the regional linear and a specified drift;
    OrdinaryKriging3D; each part digests the estimates, the variances and the variogram attributes, and (lane
    cov-nf-d) the object's `digest_`, read before and after `execute`, which must not move it."""
    x, y, z, s = _geostat_fixture(200, "fn-geostat-kriging")
    gx = np.linspace(0.0, 10.0, 20)
    gy = np.linspace(0.0, 8.0, 15)
    px = np.round(_hw((64,), "fn-geostat-kriging:px", 0.0, 10.0).astype(np.float64), 3)
    py = np.round(_hw((64,), "fn-geostat-kriging:py", 0.0, 8.0).astype(np.float64), 3)
    ps = np.round(0.1 * px * py, 4)
    w = np.round(0.05 * (x + y), 4)

    def ok_fit():
        k = ml.OrdinaryKriging(x, y, z, variogram_model="spherical", nlags=8)
        return _functions_d(k.lags, k.semivariance, k.variogram_model_parameters,
                            *_geostat_execute_kept(k, lambda q: q.execute("grid", gx, gy)))

    def ok_aniso():
        k = ml.OrdinaryKriging(x, y, z, variogram_model="exponential", variogram_parameters=[1.0, 4.0, 0.05],
                               anisotropy_scaling=2.0, anisotropy_angle=30.0)
        return _functions_d(*_geostat_execute_kept(k, lambda q: q.execute("points", px, py)))

    def sk():
        k = ml.SimpleKriging(x, y, z, mean=2.0, variogram_model="matern",
                             variogram_parameters={"psill": 1.0, "range": 2.0, "nugget": 0.1, "nu": 1.5})
        return _functions_d(*_geostat_execute_kept(k, lambda q: q.execute("points", px, py)))

    def uk():
        k = ml.UniversalKriging(x, y, z, variogram_model="gaussian", variogram_parameters=[0.5, 3.0, 0.05],
                                drift_terms=["regional_linear", "specified"], specified_drift=[s])
        return _functions_d(*_geostat_execute_kept(k, lambda q: q.execute("points", px, py,
                                                                            specified_drift_arrays=[ps])))

    def ok3():
        k = ml.OrdinaryKriging3D(x, y, w, z, variogram_parameters=[1.0, 5.0, 0.05])
        return _functions_d(*_geostat_execute_kept(k, lambda q: q.execute("points", px, py,
                                                                            np.round(0.05 * (px + py), 4))))

    return _functions_resident(ml, "OrdinaryKriging", lambda p: dict(
        ok_fit=ok_fit(), ok_aniso=ok_aniso(), sk=sk(), uk=uk(), ok3=ok3()), form="scalar")


@lane("fn-geostat-local")
def _(ml, X, yc, yr, Xh=None):
    """Local kriging (lane nf-kriging, 2026-12-01; RECORD OWED): 200 points of `_geostat_fixture`, 64 targets, each
    kriged from its 12 nearest data points (ties to the lower index; the fixture repeats one data point so a tie
    is met); OrdinaryKriging, SimpleKriging and OrdinaryKriging3D; each part digests the estimates and variances."""
    x, y, z, _s = _geostat_fixture(200, "fn-geostat-local")
    x[1], y[1] = x[0], y[0]
    px = np.round(_hw((64,), "fn-geostat-local:px", 0.0, 10.0).astype(np.float64), 3)
    py = np.round(_hw((64,), "fn-geostat-local:py", 0.0, 8.0).astype(np.float64), 3)
    px[0], py[0] = x[0] + 1.0, y[0]
    w = np.round(0.05 * (x + y), 4)
    params = [1.0, 3.0, 0.1]
    return _functions_resident(ml, "OrdinaryKriging", lambda p: dict(
        ok=_functions_d(*ml.OrdinaryKriging(x, y, z, variogram_parameters=params).execute(
            "points", px, py, n_closest_points=12)),
        sk=_functions_d(*ml.SimpleKriging(x, y, z, mean=2.0, variogram_model="exponential",
                                          variogram_parameters=params).execute("points", px, py,
                                                                               n_closest_points=12)),
        ok3=_functions_d(*ml.OrdinaryKriging3D(x, y, w, z, variogram_parameters=params).execute(
            "points", px, py, np.round(0.05 * (px + py), 4), n_closest_points=12))), form="scalar")


_batch_decl(_FUNCTIONS_BATCH_NA, "fn-geostat-variogram", "fn-geostat-fit", "fn-geostat-kriging", "fn-geostat-local")
