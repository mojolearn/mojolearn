"""THE MEDIMG LANE'S HOST SURFACE FRAGMENT (lane nf-medimg, 2026-12-01).

Owned by the `medimg` expansion lane and merged by host_surface.py at import
(`EXPANSION_LANES`). Literal data only: no imports, no calls but dict(...).
The lane adds the medical imaging functions of `mojolearn.medimg` (the
segmentation metrics, connected regions, binary morphology, registration): the
GPU binding `_mojolearn_x_medimg` (bindings/build_x_medimg.sh) and its CPU
column `_mojolearn_x_medimg_host`.
"""
GPU_BINDINGS = ("_mojolearn_x_medimg",)
FAMILIES = (
    dict(
        family="x_medimg",
        binding="_mojolearn_x_medimg_host",
        routes="_mojolearn_x_medimg",
        loaded_by="_backend._HOST_MODULES",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        # lane nf-medimg (2026-12-01): RECORD OWED (the next release record)
        training_lanes=("fn-medimg-seg-metrics", "fn-medimg-regions", "fn-medimg-registration"),
        inference_lanes=(),
        forest_kinds=(),
        classes=("medimg.compute_dice", "medimg.compute_iou", "medimg.get_confusion_matrix",
                 "medimg.compute_confusion_matrix_metric", "medimg.compute_volume_similarity",
                 "medimg.compute_hausdorff_distance", "medimg.compute_average_surface_distance", "medimg.label",
                 "medimg.region_sizes", "medimg.get_largest_connected_component_mask", "medimg.binary_fill_holes",
                 "medimg.binary_erosion", "medimg.binary_dilation", "medimg.binary_opening",
                 "medimg.binary_closing", "medimg.register_rigid", "medimg.register_affine",
                 "medimg.demons_registration", "medimg.affine_transform", "medimg.warp",
                 "medimg.compose_displacement_fields"),
        display="the medical imaging functions",
        host_modules=("medimg/host/seg_host.mojo", "medimg/host/region_host.mojo", "medimg/host/reg_host.mojo",
                      "medimg/host/native.mojo", "medimg/body.mojo", "medimg/region_body.mojo",
                      "medimg/reg_body.mojo", "medimg/reg_finish.mojo", "medimg/reg_plan.mojo", "medimg/finish.mojo",
                      "medimg/plan.mojo", "medimg/words.mojo"),
        exports=(
            "x_medimg_host_numeric_mode", "x_medimg_host_vendor", "x_medimg_host_column", "x_medimg_host_sabotage",
            "x_medimg_numeric_mode", "x_medimg_vendor", "medimg_native_api_v1", "x_medimg_call",
        ),
        gate="tools/identity_break.py (cpu-identity-gate.yml)",
        wheel_note="Ships: the medimg lane's CPU route (segmentation metrics, connected regions, morphology, "
                   "registration).",
        ships_in_wheel=True,
    ),
)
TRAINING_LANE_NAMES = {
    "fn-medimg-seg-metrics": "the segmentation metrics (overlap counts and surface distances)",
    "fn-medimg-regions": "connected regions and binary morphology",
    "fn-medimg-registration": "rigid, affine and demons registration and the transforms",
}
PUBLIC_PENDING_LANES = {"fn-medimg-seg-metrics": "no reference", "fn-medimg-regions": "no reference",
                        "fn-medimg-registration": "no reference"}
