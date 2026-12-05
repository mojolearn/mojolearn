"""THE SURVX LANE'S HOST SURFACE FRAGMENT (lane nf-survx, 2026-12-01).

Owned by the `survx` expansion lane and merged by host_surface.py at import
(`EXPANSION_LANES`). Literal data only: no imports, no calls but dict(...).
The survx family (release family `survx`, bindings/release_families.json):
the Aalen-Johansen estimator, the Fine-Gray and cause-specific Cox models of
competing risks and the parametric accelerated failure time models, one host
binding `_mojolearn_x_survx_host` loaded by the glue itself
(bindings/mojolearn/_survx_door.py). The GPU binding `_mojolearn_x_survx` (lane
cov-nf-b, GPU-gap round, 2026-12-01; bindings/build_x_survx.sh) runs the reads and
the accelerated failure time fits on the device from the same bodies; the host
binding exports the same RUN entry (the host column) so it routes the GPU name on a
CPU-only installation. The Fine-Gray and cause-specific fits call the survival
family's Cox door compiled into this binding (bindings/survx_cr_door.mojo), which
runs the survival GPU image for a GPU call.
"""
GPU_BINDINGS = ("_mojolearn_x_survx",)
FAMILIES = (
    dict(
        family="x_survx",
        binding="_mojolearn_x_survx_host",
        routes="_mojolearn_x_survx",
        loaded_by="bindings/mojolearn/_survx_door.py",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=(
            # lane nf-survx (2026-12-01); RECORD OWED
            "fn-survx-aj",
            "fn-survx-finegray",
            "fn-survx-csh",
            "fn-survx-aft",
            # lane fault-verify (2026-12-02): digest_, training_digest_ and check of every class; RECORD OWED
            "fn-survx-digest",
            "fn-survx-check",
        ),
        inference_lanes=(),
        forest_kinds=(),
        classes=("AalenJohansenFitter", "FineGrayFitter", "CauseSpecificCoxFitter", "WeibullAFTFitter",
                 "ExponentialAFTFitter", "LogNormalAFTFitter", "LogLogisticAFTFitter"),
        display="competing risks and parametric survival (Aalen-Johansen, Fine-Gray, cause-specific Cox, AFT models)",
        host_modules=(
            "survx/common.mojo", "survx/aj.mojo", "survx/finegray.mojo", "survx/aft.mojo", "survx/aft_body.mojo",
            "survx/dmath.mojo", "survx/reads.mojo", "core/d64_words.mojo", "core/soft_f64.mojo",
            "bindings/survx_family_door.mojo", "bindings/survx_aj_door.mojo", "bindings/survx_cr_door.mojo",
            "bindings/survx_aft_door.mojo", "bindings/survx_run_door.mojo",
            # compiled in from the survival family (read and called, never edited)
            "survival/common.mojo", "survival/km.mojo", "survival/cox.mojo", "survival/scan.mojo",
            "survival/w64.mojo", "survival/run.mojo", "survival/metrics.mojo", "core/tails64.mojo",
            "bindings/survival_cox_door.mojo", "bindings/survival_unpack.mojo",
        ),
        exports=(
            "x_survx_call",
            "x_survx_host_numeric_mode", "x_survx_host_vendor", "x_survx_host_column", "x_survx_host_sabotage",
            # GPU-gap round: the RUN entry and read-backs of the GPU binding, the host column behind them
            # x_survx_run: deleted (lane typed-core-L8 wave 5; the GPU image's typed table x_survx_native_api_v1,
            # which this host binding does not export)
            "x_survx_numeric_mode", "x_survx_vendor",
        ),
        gate="tools/identity_break.py (cpu-identity-gate.yml)",
        wheel_note="Ships: the survx family (host cores, every installation; the CPU route of the reads and the "
                   "AFT fits beside the GPU binding).",
        ships_in_wheel=True,
    ),
)
TRAINING_LANE_NAMES = {
    "fn-survx-aj": "AalenJohansenFitter: cumulative incidence, delta-method variance, log(-log) band, left truncation, weights, timeline reads",
    "fn-survx-finegray": "FineGrayFitter: the IPCW counting-process rows, Breslow and Efron fits through the survival Cox door, robust variance, cumulative incidence",
    "fn-survx-csh": "CauseSpecificCoxFitter: one Cox fit per cause, weights, left truncation, robust variance, the cumulative incidence of each cause",
    "fn-survx-digest": "digest_ and training_digest_ of every survx class, stable across reads and a read-only call",
    "fn-survx-check": "check of the survx classes: the GPU and CPU answers of one fitted model compared",
    "fn-survx-aft": "WeibullAFTFitter, ExponentialAFTFitter, LogNormalAFTFitter, LogLogisticAFTFitter: Newton fits, variance, L2 penalty, intercept-only, curve and quantile predictions",
}
PUBLIC_PENDING_LANES = {
    "fn-survx-aj": "no reference",
    "fn-survx-finegray": "no reference",
    "fn-survx-csh": "no reference",
    "fn-survx-aft": "no reference",
    "fn-survx-digest": "no reference",
    "fn-survx-check": "no reference",
}
