# New families integration (lane nf-integrate-1, 2026-12-01)

Seventeen code-only lanes (nf-*) wrote seventeen families. Lane nf-integrate-1 merged them into
`lane/nf-integrate-1` (from `origin/lane/post090-next`) and made every shared-file registration. Nothing has been
compiled, imported or run. Each family's own `<family>/REGISTRATION.md` and `docs/families/<family>.md` hold the
detail; this file is the orchestrator's list.

## 1. The families

GPU = a device binding (both tiers, `darwin_metal1`); every family has a host binding. Native checks are in
`checks/native_tests/` (TestSuite files; the second line names the columns). Python tests are
`python/mojolearn/tests/test_<family>_*.py` (boundary only).

| family | lane | public names (module) | bindings | native checks |
|---|---|---|---|---|
| randstreams | nf-randstreams | `RandomStream`, `Sobol`, `Halton` (top level and `mojolearn.randstreams`) | `_mojolearn_x_randstreams`, `_host` | randstreams_checks (cpu) |
| statespace | nf-kalman | `KalmanFilter`, `ExtendedKalmanFilter`, `UnscentedKalmanFilter`, `UnobservedComponents(Results)` | `_mojolearn_x_statespace`, `_host` | statespace_kalman (cpu), statespace_device (gpu) |
| seqmc | nf-particle-hmm | `CategoricalHMM`, `GaussianHMM`, `ConvergenceMonitor`, `ParticleFilter`, `LinearGauss`, `MVLinearGauss`, `StochVol`, `BearingsOnly` (top level and module) | `_mojolearn_x_seqmc`, `_host` | seqmc_hmm_check, seqmc_pf_check (cpu) |
| signal | nf-signal | `mojolearn.signal` (file `_signal_api.py`): lfilter, sosfilt, filtfilt, sosfiltfilt, upfirdn, resample_poly, get_window, firwin, butter, cheby1, cheby2, lfilter_zi, sosfilt_zi, welch, periodogram, stft, istft, spectrogram, csd, ... | `_mojolearn_x_signal`, `_host` | signal_check (cpu gpu) |
| astro | nf-orbit | `mojolearn.astro`: 28 functions (quaternions, frames, geodesy, Kepler, propagate_orbits, ballistic_trajectory) | `_mojolearn_x_astro`, `_host` | astro_check (cpu) |
| mcrisk | nf-montecarlo | `mojolearn.mcrisk`: Black-Scholes and Greeks, implied_volatility, simulate_gbm/ou/heston, mc_european/asian/barrier/american, VaR/ES, 5 copulas | `_mojolearn_mcrisk`, `_host` (manifest family) | mcrisk_bs, mcrisk_paths, mcrisk_risk, mcrisk_copula (cpu gpu) |
| optimize | nf-lpqp | `mojolearn.optimize`: solve_qp, linprog, minimize, OptimizeResult, QPResult, QPInfo | `_mojolearn_x_optimize`, `_host` | optimize (cpu gpu) |
| survx | nf-survx | `AalenJohansenFitter`, `FineGrayFitter`, `CauseSpecificCoxFitter`, four AFT fitters (top level and module) | `_mojolearn_x_survx_host` (CPU only) | survx_check (cpu) |
| mixedmodels | nf-mixed | `mojolearn.mixedmodels`: GEE, MixedLM, MixedGLM (+ Results), families, cov_struct | `_mojolearn_x_mixedmodels_host` (CPU only) | mixedmodels_check (cpu) |
| causal | nf-causal | 17 names at the top level and in `mojolearn.causal` (propensity, IPW, DRLearner, matching, S/T/X learners, uplift and Qini curves) | `_mojolearn_x_causal_host` (CPU only) | causal_check (cpu) |
| conformal | nf-conformal | `mojolearn.conformal`: split / cross / CQR / ACI functions, MAPIE metrics, three estimator wrappers | `_mojolearn_x_conformal_host` (CPU only) | conformal (cpu) |
| bayes | nf-mcmc | `mojolearn.bayes`: RandomWalkMetropolis, HMC, NUTS, MCMC, rhat, ess, mcse, summary, four models | `_mojolearn_x_bayes`, `_host` | bayes_check (cpu gpu) |
| pharmadev | nf-pharmadev | `mojolearn.pharmadev`: nca, bioequivalence, drm, pbpk_simulate | `_mojolearn_pharmadev`, `_host` (manifest family) | pharmadev_check (cpu) |
| chem | nf-chem | `mojolearn.chem`: read_smiles, morgan_fingerprint, path_fingerprint, molecular_descriptors, DESCRIPTOR_NAMES, butina_clustering, maxmin_pick | `_mojolearn_chem`, `_host` (manifest family) | chem_check (cpu), chem_device_check (gpu) |
| geostat | nf-kriging | `vario_estimate`, `standard_bins`, `VariogramModel`, `SimpleKriging`, `OrdinaryKriging`, `UniversalKriging`, `OrdinaryKriging3D` (top level and module) | `_mojolearn_geostat`, `_host` (manifest family) | geostat_check (cpu) |
| pde | nf-pde | `mojolearn.pde`: heat, advection, wave, shallow_water, spectral_poisson, spectral_heat, spectral_burgers | `_mojolearn_x_pde`, `_host` | pde_check (cpu gpu) |
| medimg | nf-medimg | `mojolearn.medimg`: MONAI-style segmentation metrics, label / morphology, rigid / affine / demons registration, warps | `_mojolearn_x_medimg`, `_host` | medimg_seg, medimg_regions, medimg_registration (cpu gpu) |

Every public name is in `docs-site/api_exclude.txt` ("not yet in a release verification"); nothing went to docs-site
or README. Lanes: 4 to 8 per family, declared in `bindings/lane_tests/<family>.json`, RECORD OWED (release only);
137 sabotage arms in `tools/identity_lanes/coverage_sabotage.tsv` (release only; `git apply --check` is the round's
static check).

## 2. The `-O0` compile list (laptop, orchestrator only, one group at a time)

The command per host group (the runner of `~/mojolearn-evidence/build-20261129/o0-check-main-pass2/run.sh`, pointed
at `~/mojolearn-wt/nf-integrate-1`):

    MOJOLEARN_COMPILE_SLOTS=1 MOJOLEARN_COMPILE_JOBS=1 MOJOLEARN_MOJO_BUILD_FLAGS=-O0 nice -n 10 \
      bash tools/compile_slot.sh sh bindings/merged_build.sh host --group <group> --outdir <dir>

Order: randstreams first (seqmc, mcrisk and bayes now draw through `randstreams/stream.mojo`, so its errors would
show in theirs), then smallest source first:

1. `_mojolearn_native_x_randstreams_host` (2.3k lines)
2. `_mojolearn_native_x_survx_host` (2.7k; compiles the survival Cox door in)
3. `_mojolearn_native_geostat_host` (3.4k)
4. `_mojolearn_native_x_conformal_host` (3.5k)
5. `_mojolearn_native_x_pde_host` (3.5k; compiles x_fft)
6. `_mojolearn_native_x_mixedmodels_host` (3.6k)
7. `_mojolearn_native_chem_host` (3.6k)
8. `_mojolearn_native_pharmadev_host` (3.8k; compiles pkpd's engine)
9. `_mojolearn_native_x_causal_host` (3.9k; compiles the glm host solvers)
10. `_mojolearn_native_x_bayes_host` (4.0k)
11. `_mojolearn_native_astro_host` (4.3k; imports pkpd/bodies.mojo, pkpd/ode_bodies.mojo)
12. `_mojolearn_native_x_statespace_host` (4.4k)
13. `_mojolearn_native_optimize_host` (4.5k; imports pmx/words.mojo)
14. `_mojolearn_native_x_seqmc_host` (4.6k)
15. `_mojolearn_native_mcrisk_host` (5.1k; x_prep/stats.mojo)
16. `_mojolearn_native_x_signal_host` (5.5k; compiles x_fft host and device passes)
17. `_mojolearn_native_x_medimg_host` (6.4k; compiles image bodies)

The thirteen GPU groups (`_mojolearn_native_<family>` for randstreams, statespace, seqmc, signal, astro, mcrisk,
optimize, bayes, pharmadev, chem, geostat, pde, medimg) are first compiled by the GitHub build. Then the native
checks of section 1 on the CPU column, and the Apple units of the thirteen GPU families on the laptop before the
round (AGENTS.md "Apple compiles start on the laptop").

## 3. What each lane left unbuilt (owed work, each needs its lane)

- randstreams: Sobol beyond d = 37 (Joe-Kuo table past degree 7); `permutation(array)`; `dtype` / `out` keywords.
- statespace: nonlinear smoothers, time-varying matrices, pykalman `em` / `sample`, statsmodels cycle / AR / exog.
- seqmc: an ops Program as the PF model; Rao-Blackwellized PF (needs statespace); hmmlearn `sample`; full / tied
  covariances; multinomial / residual / SSP resampling.
- signal: the lane is still extending it (wavelets, change points); re-merged at the end of this lane.
- mcrisk: vine copulas; Frank / Gumbel density for d > 2; Frank theta < 0.
- optimize: portfolio construction (mean-variance, min variance, risk parity, Black-Litterman, Ledoit-Wolf);
  minimize over an ops Program; L-BFGS-B bounds; block forms for one large problem.
- survx: random survival forests (needs a forest-builder interface, section 5).
- causal: the GPU route of the meta-learners.
- conformal: MAPIE TimeSeriesRegressor / EnbPI, CrossConformalClassifier, "gamma" and "top_k" scores, RAPS lambda
  search.
- bayes: user models through an ops Program (batched-chain driver).
- pharmadev: MCP-Mod contrast tests.
- chem: Crippen logP (`MolLogP`) and the rule-of-five flags (needs the Wildman-Crippen table); MPNN (section 5).
- geostat: co-kriging (LMC).
- pde: FNO and DeepONet (section 5).
- medimg: nothing in scope (B-spline registration, watershed, level sets were out of scope).

## 4. Compare once against the reference library (constants, tables and formulas written from memory)

Each item is one comparison, run once, its numbers stored as a fixture (AGENTS.md "Testing is in Mojo": no reference
math in a Python test).

- [ ] Sobol direction numbers (`randstreams/qmc.mojo`, d <= 37): `scipy.stats.qmc.Sobol(d, scramble=False).random_base2(m)`.
- [ ] Halton radical inverse and the linear digit scramble (`randstreams/qmc.mojo`): `scipy.stats.qmc.Halton(scramble=False)`.
- [ ] Atomic weights B 10.812, S 32.067, Se 78.971, Si 28.086 and the rest of `chem/graph.mojo elem_weight`:
      `rdkit.Chem.Descriptors.MolWt` / `rdkit.Chem.GetPeriodicTable().GetAtomicWeight`.
- [ ] TPSA rows (N 13.60 `[N](=*)#*`, 8.39 `[n](=*)(:*):*`, fallbacks 30.5 - 8.2 n + 1.5 h and 28.5 - 8.6 n + 1.5 h;
      `chem/descriptors.mojo tpsa_atom`): `rdkit.Chem.rdMolDescriptors.CalcTPSA`.
- [ ] Butina centroid marking and tie order (`chem/select.mojo`): `rdkit.ML.Cluster.Butina.ClusterData`.
- [ ] Morgan bit assignment (`chem/morgan.mojo`): `rdkit.Chem.rdFingerprintGenerator.GetMorganGenerator`.
- [ ] Aalen-Johansen variance third term -2 sum (F(t) - F(t_v)) S(t_{v-1}) k_v / n_v^2 (`survx/aj.mojo`):
      `lifelines.AalenJohansenFitter(calculate_variance=True)`.
- [ ] Fine-Gray standard errors (`survx/finegray.mojo`): R `cmprsk::crr` (documented to differ; record by how much).
- [ ] AFT penalizer scaling (`survx/aft.mojo`): `lifelines.WeibullAFTFitter(penalizer=...)`.
- [ ] Qini and uplift curves and their AUC normalizations (`causal/uplift.mojo`): `sklift.metrics.qini_curve`,
      `uplift_curve`, `qini_auc_score`, `uplift_auc_score`.
- [ ] Default PBPK physiology (cardiac output 336 L/h and the eleven flows, tissue volumes; `pharmadev/pbpk_defaults.mojo`):
      PK-Sim / `httk` standard human (name the source table in the file).
- [ ] NCA lambda_z selection (adjusted R^2 rule, `pharmadev/nca_bodies.mojo`): `PKNCA::pk.nca` (adj.r.squared.factor).
- [ ] TOST confidence intervals (`pharmadev`): `PowerTOST::CI.BE`.
- [ ] drc self-start and SEs (`pharmadev/drc_bodies.mojo`): R `drc::drm(fct=LL.4())`.
- [ ] hmmlearn MAP `decode` score (sum of max posteriors, `bindings/seqmc_hmm_door.mojo`):
      `hmmlearn.hmm.CategoricalHMM.decode(algorithm="map")`.
- [ ] hmmlearn Baum-Welch priors (`seqmc/hmm.mojo`): `hmmlearn.hmm.GaussianHMM.fit`.
- [ ] Stan window schedule and dual-averaging constants (`bayes/schedule.mojo`): `numpyro.infer.NUTS` / CmdStan
      `adapt` defaults; ArviZ `rhat` / `ess` / `mcse` (`bayes/diagnostics.mojo`).
- [ ] OSQP defaults (rho, sigma, alpha, adaptive rho; `optimize/qp_body.mojo`): `osqp.OSQP().setup`.
- [ ] PDLP restarts (`optimize/lp_body.mojo`): OR-Tools PDLP.
- [ ] SciPy Nelder-Mead coefficients and accept tests (`mixedmodels/nm.mojo`, `optimize/min_body.mojo`):
      `scipy.optimize.minimize(method="Nelder-Mead")`.
- [ ] GEE AR(1) moment estimator (`mixedmodels/gee.mojo`): `statsmodels.genmod.cov_struct.Autoregressive` (differs by
      design; record), R `geepack`.
- [ ] MixedGLM Laplace covariance (`mixedmodels/glmm.mojo`): `lme4::glmer` (use.hessian = FALSE).
- [ ] UnobservedComponents diffuse prior 1e6 x scale for the smoothed states (`statespace/structural.mojo`):
      `statsmodels.tsa.UnobservedComponents`.
- [ ] Copula Frank root bisection and the Debye function (`mcrisk/copula.mojo`): `statsmodels.distributions.copula`.
- [ ] Black-Scholes Greeks units (`mcrisk/bs.mojo`): `py_vollib.black_scholes.greeks.analytical`.
- [ ] WGS-84 constants, J2 = 1.08262668e-3, IAU 2000 ERA (`astro/geodesy.mojo`, `astro/orbit.mojo`, `astro/frames.mojo`):
      `pymap3d`, `astropy.coordinates`, `poliastro`.
- [ ] Vincenty convergence and the Bowring refinement (`astro/geodesy.mojo`): `pymap3d.vincenty`.
- [ ] Window families and the Kaiser I0 series (`signal/windows.mojo`), Chebyshev designs (`signal/design.mojo`):
      `scipy.signal.get_window`, `cheby1`, `cheby2`, `butter`.
- [ ] PyKrige variogram fit objective and defaults (`geostat/fit.mojo`): `pykrige.ok.OrdinaryKriging(...).variogram_model_parameters`.
- [ ] MONAI empty-mask rules and the percentile Hausdorff (`medimg/`): `monai.metrics.compute_hausdorff_distance`,
      `compute_dice`.
- [ ] MAPIE conformity scores and the randomized APS rule (`conformal/`): `mapie.classification` (APS, RAPS).

## 5. Cross-family requests

- Neural layer kinds: FNO (a spectral-conv autograd op, a Sequential layer kind) and DeepONet (a two-input container)
  for pde (`pde/REGISTRATION.md` section 8); graph-conv and readout kinds in `Sequential` for the chem MPNN
  (`chem/REGISTRATION.md`). Both belong to the neural family's shared files (autograd/, sequence/,
  `_x_sequence_layers.py`); not on `post090-neural-1` either.
- Random survival forests (survx): a forest-builder interface that takes a per-fit unique-time table and a float64
  Nelson-Aalen leaf (`docs/families/survx.md` "Left").
- Portfolio construction: owed by nf-lpqp (mean-variance, min variance, risk parity, Black-Litterman, Ledoit-Wolf)
  over `optimize`'s QP.
- Rao-Blackwellized particle filter: seqmc over statespace's `kf_update_v` / `kf_filter_one`.
- Meta-learner GPU route (causal): a device binding composing the GPU logistic and least-squares entries.

## 6. Integration decisions (where REGISTRATION files disagreed with the tree)

- mcrisk, geostat, chem and pharmadev keep bindings named `_mojolearn_<family>`. `host_surface._read_expansion_fragment`
  refuses a fragment whose GPU binding is not `_mojolearn_x_<lane>` (or whose family is not `x_<lane>`), so these
  four are manifest families as pkpd is: an entry in `host_surface.FAMILIES`, their lane names and pending rows in
  the manifest dicts, their GPU bindings in `_backend`'s binding tuple and the classical FAST set. Their fragments and
  doors (`_surface_mcrisk.py`, `_expansion_mcrisk.py`, `_surface_geostat.py`; chem's proposed pair) were removed.
- causal's fragment routed its host binding; a fragment routes only its GPU binding or None: `routes=None`.
- Every expansion lane has a door (`_classical_host._merge_expansion_doors` imports `_expansion_<lane>`): empty doors
  written for survx and mixedmodels.
- Development-group keys follow the binding name (`x_survx`, `x_conformal`, `x_causal`), as `x_survival`.
- `LANE_REVISIONS` / `NON_SIZE_REVISIONS`: none for the new lanes (the fn-fft lanes' rule; randstreams, chem and
  geostat proposed entries). Fixture floors are the defaults.
- `tools/identity_lanes/chem.py` became `functions_chem.py`: fragments load in file-name order and it uses
  `functions.py`'s `_FUNCTIONS_BATCH_NA`.
- pharmadev's optional `pharmacometrics` aliases (nca, bioequivalence, drm, pbpk_simulate) were not added.
- Native-check wrappers were moved, not copied, and those without TestSuite got `test_*` functions.
- The four manifest families are in every packaging list that names pkpd (`packaging/linux/build_sets.sh`,
  `packaging/macos/build_release_wheel.sh`, `pack_wheel.py`, both smokes) and in
  `tools/verify_linux_surface_qualification.py`. Found on the way: the macOS FAST_CLASSICAL_SCRIPTS lacked
  `build_pkpd.sh` while its names list carried `_mojolearn_pkpd`; added.
- The endpoint inventory (`tools/verification_endpoints.py`) needs every public method reached by a lane: the
  randstreams, seqmc and causal lanes now also call `standard_exponential` / `standard_gamma` / `reset`,
  `get_params` / `set_params` (round trip), `GaussianHMM.score` / `predict` / `predict_proba`, `fit_predict`,
  `estimate_ate`, `conf_int` and the meta-learners' `predict`. `tools/public_runtime_inventory.py` reads
  `_signal_api`'s `signal = _sys.modules[__name__]` as the module itself; causal's door `_EXPORTS` is a literal.
- The conformal lanes' two `@floor` declarations were dropped (`tools/fixture_floors.py` cannot read their sizes).
- pharmadev's lane fragment had one closing parenthesis too many (`fn-pharmadev-pbpk`); fixed.
- seqmc, mcrisk and bayes draw through `randstreams/stream.mojo` (`rs_*`); seqmc's uniforms are now [0, 1) (bits
  change for seqmc); mcrisk and bayes keep their words.
