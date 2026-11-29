"""THE IMAGE LANE'S HOST SURFACE FRAGMENT (lane image-resample, 2026-11-29).

Owned by the `image` expansion lane and merged by host_surface.py at import
(`EXPANSION_LANES`). Literal data only: no imports, no calls but dict(...).
The lane adds the image and volume resampling functions of `mojolearn.image`
(resize, rescale, zoom, map_coordinates, spline_filter, spline_filter1d,
resample_to_spacing): the GPU binding `_mojolearn_x_image`
(bindings/build_x_image.sh) and its CPU column `_mojolearn_x_image_host`.
"""
GPU_BINDINGS = ("_mojolearn_x_image",)
FAMILIES = (
    dict(
        family="x_image",
        binding="_mojolearn_x_image_host",
        routes="_mojolearn_x_image",
        loaded_by="_backend._HOST_MODULES",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        # lane image-resample (2026-11-29): RECORD OWED (the next release record)
        training_lanes=("fn-image-resample",),
        inference_lanes=(),
        forest_kinds=(),
        classes=("image.resize", "image.rescale", "image.zoom", "image.map_coordinates", "image.spline_filter",
                 "image.spline_filter1d", "image.resample_to_spacing"),
        display="the image and volume resampling functions",
        host_modules=("image/host/resample_host.mojo", "image/host/image_native.mojo", "image/resample_body.mojo",
                      "image/image_plan.mojo", "image/image_words.mojo"),
        exports=(
            "x_image_host_numeric_mode", "x_image_host_vendor", "x_image_host_column", "x_image_host_sabotage",
            "x_image_numeric_mode", "x_image_vendor", "image_native_api_v1", "x_image_call",
        ),
        gate="tools/identity_break.py (cpu-identity-gate.yml)",
        wheel_note="Ships: the image lane's CPU route (resize, rescale, zoom, map_coordinates, spline filters, "
                   "resampling to a spacing).",
        ships_in_wheel=True,
    ),
)
TRAINING_LANE_NAMES = {
    "fn-image-resample": "the image and volume resampling functions on host and device-resident inputs",
}
PUBLIC_PENDING_LANES = {"fn-image-resample": "no reference"}
