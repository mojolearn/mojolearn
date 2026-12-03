# medimg: what the integrator registers (lane nf-medimg, 2026-12-01)

The lane created only new files. Every edit below goes into an existing shared file and is the integrator's. The
family is `medimg` (release family), its expansion lane `medimg`, its bindings `_mojolearn_x_medimg` (GPU) and
`_mojolearn_x_medimg_host` (CPU column), built like the image family's (`bindings/build_x_image.sh`).

## New files that sit outside `medimg/` (named by the tree's conventions for a family's own binding)

`bindings/_mojolearn_x_medimg.mojo`, `bindings/_mojolearn_x_medimg_host.mojo`, `bindings/build_x_medimg.sh`,
`bindings/build_x_medimg_host.sh`, `python/mojolearn/_expansion_medimg.py`, `python/mojolearn/_surface_medimg.py`.
They are new and owned by this family only (the loaders find them by these names). If the integrator wants the
lane's literal path rule kept, they move as they are; nothing else names them.

## Generated files

    the per-binding build (tools/merged_bindings.py entry)     # writes build/entry/entry__mojolearn_x_medimg.mojo and
                                                 # entry__mojolearn_x_medimg_host.mojo (the @export PyInit)

## bindings/merged_groups.json (one family per group, as image)

In BOTH device sets (the two places `_mojolearn_native_image` appears):

    "_mojolearn_native_medimg": [
     "_mojolearn_x_medimg"
    ],

In the host set (beside `_mojolearn_native_image_host`):

    "_mojolearn_native_medimg_host": [
     "_mojolearn_x_medimg_host"
    ],

In `darwin_metal1` (after `"_mojolearn_x_image"`): `"_mojolearn_x_medimg"` (build_x_medimg.sh passes
`--target-accelerator metal:1` on macOS, as build_x_image.sh).

## bindings/development_groups.json

Device groups (beside `"x_image": ["_mojolearn_x_image"]`): `"x_medimg": ["_mojolearn_x_medimg"],`
Host groups (beside `"x_image": ["_mojolearn_x_image_host"]`): `"x_medimg": ["_mojolearn_x_medimg_host"],`

## bindings/release_families.json

- `families`: `"medimg": ["_mojolearn_x_medimg", "_mojolearn_x_medimg_host"],`
- `python` rules: `["medimg.py", "medimg"]`, `["_surface_medimg.py", "medimg"]`, `["_expansion_medimg.py", "medimg"]`
- `lanes` / `lane_shared`: run `python3 tools/release_families.py derive --write` (the three lanes are declared in
  `bindings/lane_tests/medimg.json`, each testing `medimg` only).
- Source closure: the medimg images compile the image family's bodies and its zoom and map_coordinates operations
  (`image/resample_body.mojo`, `image/image_plan.mojo`, `image/resample_device.mojo`,
  `image/host/resample_host.mojo`); a change there rebuilds medimg too (decided by `tools/release_reuse.py` from the
  closure, nothing to declare).

## python/mojolearn/__init__.py

The lazy public module `medimg` beside `image` (the same mechanism and spelling as the `"image": None` entry):
`"medimg": None,` in the lazy-module table and `"medimg",` in the names list, with the comment
`# lane nf-medimg (2026-12-01): medical imaging (mojolearn.medimg)`.

## python/mojolearn/_host_routes.py

- In both GPU route tuples (after `'_mojolearn_x_image',`): `'_mojolearn_x_medimg',`
- In both `_HOST_MODULES` maps: `'_mojolearn_x_medimg': '_mojolearn_x_medimg_host',`

## python/mojolearn/host_surface.py

`EXPANSION_LANES`, after `"image",`:

    # lane nf-medimg (2026-12-01): mojolearn.medimg (_surface_medimg.py)
    "medimg",

## Packaging, smoke and build lists

Every list that names `_mojolearn_x_image` / `_mojolearn_x_image_host` (wheel lists for Linux and macOS, the smoke
lists, `_backend` module lists, build peak rows, `tools/ops/wheel_verify_smoke_plan/*.tsv` imports) gets the
medimg pair beside it (`rg -l '_mojolearn_x_image\b'` lists them; the lane read and edited none).

## Identity lanes (tools/identity_lanes/medimg.py)

Lanes `fn-medimg-seg-metrics`, `fn-medimg-regions`, `fn-medimg-registration`, form "scalar", RECORD OWED (new
lanes: no `LANE_REVISIONS` entry is needed for a first record; if the harness asks for one, the revision string is
`nf-medimg-20261201-1`). No fixture-floor row (the fixtures are the lane's own hashed-stream arrays, every cell a
few hundred to a few thousand voxels).

## tools/identity_lanes/coverage_sabotage.tsv (TAB separated: arm, patch, bindings, side, lanes, why)

    coverage-medimg-overlap-tp-gpu	medimg/sabotage/overlap_tp_gpu.patch	build_x_medimg	gpu	fn-medimg-seg-metrics	the device overlap fold (medimg/seg_device.mojo mi_overlap_fold_kernel) counts one true positive more: the overlap and rates parts move on the device side
    coverage-medimg-sample-scale-gpu	medimg/sabotage/sample_scale_gpu.patch	build_x_medimg	gpu	fn-medimg-seg-metrics	every sampled device surface distance (mi_sample_kernel) scaled by 1.5: hausdorff, average and empty move on the device side
    coverage-medimg-overlap-fp-cpu	medimg/sabotage/overlap_fp_cpu.patch	build_x_medimg_host	cpu	fn-medimg-seg-metrics	the host overlap fold (medimg/host/seg_host.mojo) counts one false positive more: overlap and rates move on the host side
    coverage-medimg-edt-weight-cpu	medimg/sabotage/edt_weight_cpu.patch	build_x_medimg_host	cpu	fn-medimg-seg-metrics	the host distance transform's axis weight doubled: hausdorff and average move on the host side
    coverage-medimg-relabel-gpu	medimg/sabotage/relabel_gpu.patch	build_x_medimg	gpu	fn-medimg-regions	every device region label one higher (medimg/region_device.mojo mi_relabel_kernel): label and sizes move on the device side
    coverage-medimg-fill-gpu	medimg/sabotage/fill_gpu.patch	build_x_medimg	gpu	fn-medimg-regions	the device fill leaves every hole open (mi_fill_mask_kernel): holes moves on the device side
    coverage-medimg-relabel-cpu	medimg/sabotage/relabel_cpu.patch	build_x_medimg_host	cpu	fn-medimg-regions	every host region label one higher (medimg/host/region_host.mojo relabel): label and sizes move on the host side
    coverage-medimg-erode-border-cpu	medimg/sabotage/erode_border_cpu.patch	build_x_medimg_host	cpu	fn-medimg-regions	the host morphology reads outside the image as foreground: morph moves on the host side
    coverage-medimg-reg-tree-gpu	medimg/sabotage/reg_tree_gpu.patch	build_x_medimg	gpu	fn-medimg-registration	every device registration chunk sum takes its second lane twice (medimg/reg_device.mojo mi_reg_part_kernel): rigid, affine and rigid3 move on the device side
    coverage-medimg-demons-step-gpu	medimg/sabotage/demons_step_gpu.patch	build_x_medimg	gpu	fn-medimg-registration	the device demons normalizer halved: demons moves on the device side
    coverage-medimg-coords-cpu	medimg/sabotage/coords_cpu.patch	build_x_medimg_host	cpu	fn-medimg-registration	every host mapped coordinate shifted by 0.25 along the first axis: rigid, affine, rigid3 and apply move on the host side

The GPU plan (`coverage_sabotage_gpu_plan.json`) needs the four `-gpu` arms with build `build_x_medimg`.

## Native checks

`medimg/checks/seg_check.mojo`, `region_check.mojo`, `reg_check.mojo` (each `main()` over the suite of the same
stem; header `# native-check: cpu gpu`). Add them to the native-check list the runner reads (the same list as
`checks/native_tests/image_resample.mojo`), or move the three wrappers under `checks/native_tests/` as
`medimg_seg.mojo`, `medimg_regions.mojo`, `medimg_registration.mojo`.

## docs-site, README, api_exclude

- Until the release's one verification records the three lanes, add the 21 public names of `mojolearn.medimg` to
  `docs-site/api_exclude.txt` with the reason "medimg: lanes not yet recorded" (part 7: omit, never caveat).
- After the record: a docs-site page `docs-site/user_guide/medical_images.md` section "Metrics, regions and
  registration" (from `docs/families/medimg.md`), and the README family table row:
  `| Medical imaging | mojolearn.medimg | Dice, IoU, Hausdorff (95th percentile), surface distance; connected
  regions, morphology; rigid, affine and demons registration | MONAI, scikit-image, SciPy, SimpleITK |`

## State compiled into a second binary (Care: "list all its state and say why two copies are safe")

The medimg images compile `image/resample_device.mojo` (its zoom and map_coordinates operations). Its state: the
image DeviceContext slot `IMG_CTX_SLOT` and the transfer stage pool `_IMG_POOL`, both SharedSlots BY NAME: when
`_mojolearn_x_image` and `_mojolearn_x_medimg` are loaded in one process they share one context and one pool,
created by whichever loads first. Safe because both binaries are built from one commit (one layout of the slot's
struct) and neither writes the slot after creation. `IMAGE_NATIVE_TABLE` is not compiled into medimg. medimg's own
state: `MI_CTX_SLOT` (DeviceContext) and `MEDIMG_NATIVE_TABLE` (device) / the host table slot (its own name).

## Depends on other nf lanes

None.

## Coverage round (2026-12-01)

Lane cov-nf-d. Append these rows to `tools/identity_lanes/coverage_sabotage.tsv` (TAB separated: arm, patch, bindings,
side, lanes, why). Every patch applies to the tree at this lane's head (`git apply --check`); release only (AGENTS.md
"RELEASE-ONLY WORK"). The `cpu+gpu` arms change the one body both columns compile (medimg/finish.mojo, body.mojo,
region_body.mojo, reg_body.mojo, reg_finish.mojo); the one-column arms change a launch or loop the other column does
not have, the GPU ones behind `MOJOLEARN_COLUMN_CPU` where the file is compiled into both bindings, as the existing
device arms do. The lanes (tools/identity_lanes/medimg.py) gained parts rates_all, modes and metrics and calls in
label and holes: RECORD OWED (never recorded; their hashes change only there).

    coverage-medimg-finish-dice	medimg/sabotage/finish_dice.patch	build_x_medimg,build_x_medimg_host	cpu+gpu	fn-medimg-seg-metrics	the Dice finish counts one more overlap: overlap moves on both sides
    coverage-medimg-finish-iou	medimg/sabotage/finish_iou.patch	build_x_medimg,build_x_medimg_host	cpu+gpu	fn-medimg-seg-metrics	the IoU finish (ignore_empty) counts one more overlap: overlap moves on both sides
    coverage-medimg-finish-volsim	medimg/sabotage/finish_volsim.patch	build_x_medimg,build_x_medimg_host	cpu+gpu	fn-medimg-seg-metrics	the volume similarity factor 3: overlap moves on both sides
    coverage-medimg-finish-cm-rate	medimg/sabotage/finish_cm_rate.patch	build_x_medimg,build_x_medimg_host	cpu+gpu	fn-medimg-seg-metrics	the sensitivity denominator one more: rates moves on both sides
    coverage-medimg-finish-percentile	medimg/sabotage/finish_percentile.patch	build_x_medimg,build_x_medimg_host	cpu+gpu	fn-medimg-seg-metrics	the percentile rank over n, not n - 1: hausdorff moves on both sides
    coverage-medimg-finish-hausdorff	medimg/sabotage/finish_hausdorff.patch	build_x_medimg,build_x_medimg_host	cpu+gpu	fn-medimg-seg-metrics	the undirected Hausdorff takes the smaller side: hausdorff moves on both sides
    coverage-medimg-finish-average	medimg/sabotage/finish_average.patch	build_x_medimg,build_x_medimg_host	cpu+gpu	fn-medimg-seg-metrics	the average surface distance over one voxel more: average and empty move on both sides
    coverage-medimg-overlap-lane	medimg/sabotage/overlap_lane.patch	build_x_medimg,build_x_medimg_host	cpu+gpu	fn-medimg-seg-metrics	every false positive counted twice in the one overlap body: overlap and rates move on both sides
    coverage-medimg-edge	medimg/sabotage/edge.patch	build_x_medimg,build_x_medimg_host	cpu+gpu	fn-medimg-seg-metrics	the edge test ignores the next voxel along the last axis: hausdorff and average move on both sides
    coverage-medimg-edt-line	medimg/sabotage/edt_line.patch	build_x_medimg,build_x_medimg_host	cpu+gpu	fn-medimg-seg-metrics	the distance transform samples one index off their site: hausdorff and average move on both sides
    coverage-medimg-surface-lane	medimg/sabotage/surface_lane.patch	build_x_medimg,build_x_medimg_host	cpu+gpu	fn-medimg-seg-metrics	every summed surface distance 0.5 longer: average moves on both sides
    coverage-medimg-pct-cpu	medimg/sabotage/pct_cpu.patch	build_x_medimg_host	cpu	fn-medimg-seg-metrics	the host percentile upper word is the largest: hausdorff moves on the host side
    coverage-medimg-take-gpu	medimg/sabotage/take_gpu.patch	build_x_medimg	gpu	fn-medimg-seg-metrics	the device percentile reads the word before each rank: hausdorff moves on the device side
    coverage-medimg-prop	medimg/sabotage/prop.patch	build_x_medimg,build_x_medimg_host	cpu+gpu	fn-medimg-regions	the label propagation skips the last neighbour offset: label, sizes, largest and holes move on both sides
    coverage-medimg-erode-border	medimg/sabotage/erode_border.patch	build_x_medimg,build_x_medimg_host	cpu+gpu	fn-medimg-regions	erosion reads the opposite border value: morph moves on both sides
    coverage-medimg-dilate-border	medimg/sabotage/dilate_border.patch	build_x_medimg,build_x_medimg_host	cpu+gpu	fn-medimg-regions	dilation reads the opposite border value: morph moves on both sides
    coverage-medimg-region-key	medimg/sabotage/region_key.patch	build_x_medimg,build_x_medimg_host	cpu+gpu	fn-medimg-regions	the largest-region pick takes the smallest: largest moves on both sides
    coverage-medimg-on-border	medimg/sabotage/on_border.patch	build_x_medimg,build_x_medimg_host	cpu+gpu	fn-medimg-regions	the last plane of the last axis is not border: holes moves on both sides
    coverage-medimg-bincount-cpu	medimg/sabotage/bincount_cpu.patch	build_x_medimg_host	cpu	fn-medimg-regions	every host region size counted twice: sizes moves on the host side
    coverage-medimg-bincount-gpu	medimg/sabotage/bincount_gpu.patch	build_x_medimg	gpu	fn-medimg-regions	every device region size counted twice: sizes moves on the device side
    coverage-medimg-keep-cpu	medimg/sabotage/keep_cpu.patch	build_x_medimg_host	cpu	fn-medimg-regions	the host largest-component mask keeps the other regions: largest moves on the host side
    coverage-medimg-keep-gpu	medimg/sabotage/keep_gpu.patch	build_x_medimg	gpu	fn-medimg-regions	the device largest-component mask keeps the other regions: largest moves on the device side
    coverage-medimg-fill-cpu	medimg/sabotage/fill_cpu.patch	build_x_medimg_host	cpu	fn-medimg-regions	the host fill leaves every hole open: holes moves on the host side
    coverage-medimg-affine-coord	medimg/sabotage/affine_coord.patch	build_x_medimg,build_x_medimg_host	cpu+gpu	fn-medimg-registration	every affinely mapped coordinate 0.25 further: rigid, affine, rigid3, apply, metrics move on both sides
    coverage-medimg-field-coord	medimg/sabotage/field_coord.patch	build_x_medimg,build_x_medimg_host	cpu+gpu	fn-medimg-registration	the displacement subtracted: demons, apply, modes, compose move on both sides
    coverage-medimg-grad	medimg/sabotage/grad.patch	build_x_medimg,build_x_medimg_host	cpu+gpu	fn-medimg-registration	the central difference halved: rigid, affine, rigid3, metrics, demons move on both sides
    coverage-medimg-voxel-ms	medimg/sabotage/voxel_ms.patch	build_x_medimg,build_x_medimg_host	cpu+gpu	fn-medimg-registration	the mean-squares residual sign flipped: rigid, rigid3, metrics move on both sides
    coverage-medimg-voxel-corr	medimg/sabotage/voxel_corr.patch	build_x_medimg,build_x_medimg_host	cpu+gpu	fn-medimg-registration	the correlation cross sum reads f f: affine and metrics move on both sides
    coverage-medimg-demons-speed	medimg/sabotage/demons_speed.patch	build_x_medimg,build_x_medimg_host	cpu+gpu	fn-medimg-registration	the demons speed sign flipped: demons moves on both sides
    coverage-medimg-compose	medimg/sabotage/compose.patch	build_x_medimg,build_x_medimg_host	cpu+gpu	fn-medimg-registration	the composed field subtracts the first: compose moves on both sides
    coverage-medimg-metric-ms	medimg/sabotage/metric_ms.patch	build_x_medimg,build_x_medimg_host	cpu+gpu	fn-medimg-registration	the mean-squares gradient doubled: rigid, rigid3, metrics move on both sides
    coverage-medimg-metric-corr	medimg/sabotage/metric_corr.patch	build_x_medimg,build_x_medimg_host	cpu+gpu	fn-medimg-registration	the correlation metric value's sign: affine and metrics move on both sides
    coverage-medimg-step-translation	medimg/sabotage/step_translation.patch	build_x_medimg,build_x_medimg_host	cpu+gpu	fn-medimg-registration	the translation steps up the gradient: rigid, affine, rigid3, metrics move on both sides
    coverage-medimg-rot2	medimg/sabotage/rot2.patch	build_x_medimg,build_x_medimg_host	cpu+gpu	fn-medimg-registration	the 2-D rotation matrix is not orthogonal: rigid and metrics move on both sides
    coverage-medimg-level-shift	medimg/sabotage/level_shift.patch	build_x_medimg,build_x_medimg_host	cpu+gpu	fn-medimg-registration	the pyramid grid shift a quarter voxel off: rigid and affine move on both sides
    coverage-medimg-scipy-offset	medimg/sabotage/scipy_offset.patch	build_x_medimg,build_x_medimg_host	cpu+gpu	fn-medimg-registration	the scipy offset adds A c: rigid, affine, rigid3, apply, metrics move on both sides
    coverage-medimg-gather-cpu	medimg/sabotage/gather_cpu.patch	build_x_medimg_host	cpu	fn-medimg-registration	every host linear gather 0.5 higher: apply and modes move on the host side
    coverage-medimg-gather-gpu	medimg/sabotage/gather_gpu.patch	build_x_medimg	gpu	fn-medimg-registration	every device linear gather 0.5 higher: apply and modes move on the device side
    coverage-medimg-smooth-cpu	medimg/sabotage/smooth_cpu.patch	build_x_medimg_host	cpu	fn-medimg-registration	the host field smoothing reads one tap short: demons moves on the host side
    coverage-medimg-smooth-gpu	medimg/sabotage/smooth_gpu.patch	build_x_medimg	gpu	fn-medimg-registration	the device field smoothing reads one tap short: demons moves on the device side

### GPU-gap round (lane cov-nf-d, 2026-12-01)

compute_confusion_matrix_metric is operation 14 of the table (`MI_OP_RATES`, medimg/plan.mojo; `MI_OPERATIONS` 15):
one row per device thread (medimg/seg_device.mojo `mi_rates_kernel`) and per host task (medimg/host/seg_host.mojo
`medimg_rates_host`), both through medimg/finish.mojo `mi_rates_row`. It now takes `numeric_mode=` and `device=`.
Bits unchanged (the body the door ran before). finish-cm-rate above is the cpu+gpu arm on the body; one-column rows:

    coverage-medimg-rates-gpu	medimg/sabotage/rates_gpu.patch	build_x_medimg	gpu	fn-medimg-seg-metrics	the device rates kernel is launched with the next metric code: rates and rates_all move on the device side (lane cov-nf-d)
    coverage-medimg-rates-cpu	medimg/sabotage/rates_cpu.patch	build_x_medimg_host	cpu	fn-medimg-seg-metrics	the host rates take the next metric code: rates and rates_all move on the host side (lane cov-nf-d)

### GPU-gap round, overlap finish (lane cov-nf-d, 2026-12-01): Dice / IoU / volume similarity finish inside the
overlap operation (medimg/finish.mojo `mi_overlap_finish_row`: the device kernel `mi_overlap_finish_kernel` and the
host fold); `overlap_fp_cpu.patch` regenerated for the new context. Rows to append to the tsv:

```
coverage-medimg-finish-gpu	medimg/sabotage/finish_gpu.patch	build_x_medimg	gpu	fn-medimg-seg-metrics	medimg/seg_device.mojo medimg_overlap_device launches the finish kernel with the volume-similarity code for Dice / IoU (and Dice for volume similarity): the device's metrics move; the host column is untouched (lane cov-nf-d). Not yet measured.
coverage-medimg-finish-cpu	medimg/sabotage/finish_cpu.patch	build_x_medimg_host	cpu	fn-medimg-seg-metrics	medimg/host/seg_host.mojo medimg_overlap_host finishes with the volume-similarity code for Dice / IoU (and Dice for volume similarity): the host's metrics move; the device is untouched (lane cov-nf-d). Not yet measured.
```
