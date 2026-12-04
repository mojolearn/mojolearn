"""THE FFT LANE'S HOST SURFACE FRAGMENT (lane fft-1, 2026-11-29).

Owned by the `fft` expansion lane and merged by host_surface.py at import (`EXPANSION_LANES`). Literal data only:
no imports, no calls but dict(...). The lane's GPU binding is `_mojolearn_x_fft` (bindings/build_x_fft.sh) and
its host family `x_fft` (`_mojolearn_x_fft_host`, bindings/build_x_fft_host.sh): `mojolearn.fft`, every transform
on the device and on the host column from the same bodies (x_fft/).
"""
GPU_BINDINGS = ("_mojolearn_x_fft",)
FAMILIES = (
    dict(
        family="x_fft",
        binding="_mojolearn_x_fft_host",
        routes="_mojolearn_x_fft",
        loaded_by="_backend._HOST_MODULES",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=(
            "fn-fft-c2c",
            "fn-fft-real",
            "fn-fft-nd",
            "fn-fft-helpers",
            "fn-fft-sht",
        ),
        inference_lanes=(),
        forest_kinds=(),
        classes=(
            "fft.fft", "fft.ifft", "fft.rfft", "fft.irfft", "fft.hfft", "fft.ihfft",
            "fft.fft2", "fft.ifft2", "fft.rfft2", "fft.irfft2", "fft.fftn", "fft.ifftn", "fft.rfftn", "fft.irfftn",
            "fft.fftfreq", "fft.rfftfreq", "fft.fftshift", "fft.ifftshift",
            "fft.RealSHT", "fft.InverseRealSHT", "fft.RealVectorSHT", "fft.InverseRealVectorSHT",
        ),
        display="the discrete Fourier and spherical harmonic transforms of mojolearn.fft",
        host_modules=(
            "x_fft/fft_body.mojo", "x_fft/fft_plan.mojo", "x_fft/sht_plan.mojo", "x_fft/host/fft_host.mojo",
            "x_fft/fft_tables.mojo", "x_fft/fft_door_plan.mojo",
        ),
        exports=(
            "x_fft_host_numeric_mode", "x_fft_host_vendor", "x_fft_host_column", "x_fft_host_sabotage",
            "x_fft_call", "x_fft_run", "fft_native_api_v1", "x_fft_numeric_mode", "x_fft_vendor",
        ),
        gate="tools/identity_break.py (cpu-identity-gate.yml)",
        wheel_note="Ships: the CPU route of mojolearn.fft (every transform on an installed CPU).",
        ships_in_wheel=True,
    ),
)
TRAINING_LANE_NAMES = {
    "fn-fft-c2c": "fft and ifft over every radix (2, 3, 4, 5), a Bluestein length, crop and zero-pad, an inner axis, "
                  "and the three norms",
    "fn-fft-real": "rfft, irfft (even and odd lengths), hfft and ihfft",
    "fn-fft-nd": "fft2, ifft2, rfft2, irfft2, fftn, ifftn, rfftn and irfftn with s and axes",
    "fn-fft-helpers": "fftfreq, rfftfreq, fftshift and ifftshift",
    "fn-fft-sht": "RealSHT and InverseRealSHT on the Gauss-Legendre and equiangular grids, the three norms and the "
                  "Condon-Shortley phase option; RealVectorSHT and InverseRealVectorSHT",
}
PUBLIC_PENDING_LANES = {
    "fn-fft-c2c": "no reference",
    "fn-fft-real": "no reference",
    "fn-fft-nd": "no reference",
    "fn-fft-helpers": "no reference",
    "fn-fft-sht": "no reference",
}
