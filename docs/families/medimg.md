# The medimg family: segmentation metrics, connected regions, morphology and registration

Lane nf-medimg, 2026-12-01 (plan group 3, `FUTURE_FAMILIES_PLAN.md`: "Segmentation metrics and classical
segmentation", "Image registration"). Public module `mojolearn.medimg`, bindings `_mojolearn_x_medimg` (GPU) and
`_mojolearn_x_medimg_host` (CPU column), one table "mojolearn.medimg.v1" (`src/medimg/plan.mojo`). Every method runs
on the device and on the host column from the same bodies; the CPU column is the host column.

## Methods

| Public name | Reference | Notes |
|---|---|---|
| `compute_dice`, `compute_iou`, `get_confusion_matrix`, `compute_confusion_matrix_metric` | MONAI `monai.metrics` | one-hot `(B, C, *spatial)`, 1 to 3 spatial axes, values 0/1 (others refused; MONAI warns); `compute_dice` takes label maps and any values, as MONAI's does (`src/medimg/PROVENANCE.md`) |
| `compute_volume_similarity` | SimpleITK `LabelOverlapMeasuresImageFilter.GetVolumeSimilarity` | y_pred is the source image |
| `compute_hausdorff_distance` (max, `percentile`, `directed`), `compute_average_surface_distance` (`symmetric`) | MONAI | exact Euclidean distance transform with `spacing`; `distance_metric='euclidean'` only |
| `label`, `region_sizes` | `skimage.measure.label`, `np.bincount` | int64 labels |
| `get_largest_connected_component_mask` | MONAI `monai.transforms.utils` | uint8 mask (MONAI: bool) |
| `ndimage.binary_fill_holes` | `scipy.ndimage` | the region kernels for a 3^ndim structure in 1 to 3 dimensions, `image/ndi_binary.mojo` for any other structure, `origin`, `axes` or more dimensions; `output` refused; bool |
| `ndimage.binary_erosion`, `binary_dilation`, `binary_opening`, `binary_closing` | `scipy.ndimage` | `image/ndi_binary_entry.mojo`: this family's erosion and dilation kernels for a 3^ndim structure about its centre in 1 to 3 dimensions, `image/ndi_binary.mojo` for any other structure, `mask`, `origin`, `axes`; `iterations < 1` until no change; bool |
| `register_rigid`, `register_affine` | SimpleITK `ImageRegistrationMethod` (MeanSquares / Correlation metric, GradientDescent, shrink factors and smoothing sigmas per level) | returns scipy's `(matrix, offset)` plus the metric per level |
| `demons_registration` | SimpleITK `DemonsRegistrationFilter` | field `(ndim, *shape)` in voxels |
| `affine_transform` | `scipy.ndimage.affine_transform` | orders 0, 1 in place; 2 to 5 through `mojolearn.image`'s map_coordinates |
| `warp`, `compose_displacement_fields` | MONAI `Warp` (no batch axis), `map_coordinates(image, grid + field)` | |

## Pinned decisions (rows for the paper's hazards table)

| Method | Decision a floating value makes | What is pinned |
|---|---|---|
| overlap metrics | binarization | a word other than 0 / -0 / 1 is refused, never thresholded; counts are integers (identical by construction) |
| Dice / IoU / rates | empty volumes | MONAI's rules (`ignore_empty`: NaN; else 1.0 when both empty); zero denominators NaN; ratios in pinned float32 |
| surface distances | edge voxel | foreground with a face neighbour outside the volume or not 1.0 (scipy erosion, cross, border 0) |
| distance transform | lower-envelope pops and sample assignment | Felzenszwalb-Huttenlocher per axis, ascending axes; pop on `s <= z[k]`; a sample stays on the earlier parabola at a meeting point; +inf words are no sites |
| HD percentile | order statistic and interpolation | torch.quantile's float32 rank `q (n - 1)`, truncation and ceiling, two-branch lerp at weight 0.5; a lower word of +inf gives +inf |
| surface sums | summation order | lane-serial over 16 voxels, fixed 256-lane binary tree, chunks in order |
| empty masks | +inf vs NaN | one side empty: +inf (MONAI's +inf distances); both: NaN |
| label | region numbering | min-index propagation (Jacobi, pointer jump), numbered by first voxel in raster order; stop at the first step that changes no label (an integer test) |
| largest component | ties | larger size first, then the smaller label |
| registration | summation and update | sums per voxel in voxel order, 64-lane fixed tree, chunks in order; the p-sized step algebra in pinned float32 on the host for every column, portable sin / cos; fixed schedule: every iteration runs, no stopping test |
| registration | valid points | `0 <= c <= n - 1` on every axis of the mapped coordinate |
| demons | update threshold | zero below ITK's denominator threshold 1e-9 or outside the moving image |
| interpolation | spline weights, boundary | the image family's gather body and its modes (`src/image/resample_body.mojo`) |

No random numbers are used.

## Comparison against the references (to be measured later; nothing run here)

- Overlap metrics: MONAI 1.x `compute_dice`, `compute_iou`, `get_confusion_matrix`,
  `compute_confusion_matrix_metric` on the same float32 one-hot tensors; expect equal words below 2^24 voxels per
  volume. SimpleITK `LabelOverlapMeasuresImageFilter` for the volume similarity (to float64 rounding).
- Surface distances: MONAI `compute_hausdorff_distance(percentile=95, spacing=...)`,
  `compute_average_surface_distance(symmetric=True)` (both use scipy's float64 `distance_transform_edt`): agree to
  float32 rounding of the distances; the percentile to torch's float32 quantile. Pin `include_background`,
  `spacing`, `directed`; MONAI `use_subvoxels=False`.
- Regions and morphology: `skimage.measure.label` (same numbering: exact), `scipy.ndimage.binary_*` and
  `binary_fill_holes` (exact, as booleans), MONAI `get_largest_connected_component_mask` (exact except MONAI's tie
  order, which is unspecified).
- Registration: SimpleITK 2.x `ImageRegistrationMethod` with `SetMetricAsMeanSquares()` /
  `SetMetricAsCorrelation()`, `SetOptimizerAsGradientDescent(learningRate, numberOfIterations,
  convergenceMinimumValue=0, convergenceWindowSize=1)` (no early stop), `SetShrinkFactorsPerLevel`,
  `SetSmoothingSigmasPerLevel` with `SmoothingSigmasAreSpecifiedInPhysicalUnitsOff()`, `SetMetricSamplingStrategy(NONE)`,
  unit spacing, `Euler2DTransform` / `Euler3DTransform` / `AffineTransform` centred on the fixed image,
  `SetOptimizerScales` matching the 1 / s2 scaling. Compare the recovered transform to the known one on
  synthetic shifts and rotations (target registration error), not bits: ITK's pyramid shrinks by subsampling and
  its learning-rate handling differs.
- Demons: SimpleITK `DemonsRegistrationFilter(NumberOfIterations, StandardDeviations, SmoothDisplacementField=True,
  SmoothUpdateField=False, MaximumRMSError=0)`; compare the warped image's error against the fixed image and the
  field's RMS difference (ITK's Gaussian operator differs from scipy's taps used here).
- Transforms: `scipy.ndimage.affine_transform` and `map_coordinates` at the same order, mode and cval: agree to
  float32 rounding.
