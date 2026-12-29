# Medical images

`mojolearn.adapters.medimage` reads NIfTI volumes and DICOM series into the arrays that Mojolearn's
convolution layers and `UNet` take, and writes predicted masks back so that they line up with the scan in a
viewer. Every language package, Python included, uses the core library's own readers and writers (see
[Formats](#formats)). Each array keeps its file's orientation, spacing and header next to it.

In `identical` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs.

## Install

`pip install mojolearn` is enough: no extra and no file-format package is needed.

## From scan to mask

```python
import mojolearn
from mojolearn.adapters import medimage

# Training slices: every axial slice of each image, with its label map (0 = background, 1, 2 = structures)
X, masks = medimage.read_pairs(["case1.nii.gz", "case2.nii.gz"],
                               ["case1_seg.nii.gz", "case2_seg.nii.gz"], classes=3)

model = mojolearn.UNet(1, 3, X.shape[2:], depth=3, base_channels=16, norm="group")
model = model.configure(mojolearn.nn.DiceCELoss(), mojolearn.optim.Adam(lr=1e-3))
model = model.fit(X, masks, epochs=50, batch_size=8, seed=0)

# Segment a new scan and save the mask beside it
scan = medimage.read_image("case3.nii.gz")
labels = medimage.predict_labels(model, scan.array)
medimage.write_mask(labels, scan, "case3_seg.nii.gz")
```

The saved mask has the scan's affine and header, so a viewer such as 3D Slicer or ITK-SNAP overlays it on
the scan. The height and width of the slices must be multiples of `2 ** depth` for `UNet`.

A DICOM series works the same way: give `read_image` the directory that holds its files, and `write_mask` a
directory for the new files:

```python
scan = medimage.read_image("CT_series/")
labels = medimage.predict_labels(model, scan.array)
medimage.write_mask(labels, scan, "CT_series_seg/")
```

## Formats

The core library reads and writes these formats itself. Its `read_image`, `read_mask`, `read_pairs`,
`write_nifti`, `write_dicom` and `write_mask` have the same names and arguments in every language package (see
[Language packages](language_packages.md)):

| Format | Read | Written |
|---|---|---|
| NIfTI (`.nii`, `.nii.gz`, or a `.hdr` / `.img` pair) | yes | yes |
| Analyze (`.hdr` / `.img` pair) | yes | yes, for an image read from Analyze |
| FreeSurfer MGH (`.mgh`, `.mgz`) | yes | yes |
| Philips PAR/REC (`.par` / `.rec`) | yes | as NIfTI |
| DICOM, uncompressed (Implicit or Explicit VR Little Endian, Explicit VR Big Endian, Deflated) | yes | yes, in the source's transfer syntax |
| DICOM, RLE Lossless, JPEG Baseline, JPEG Extended (12-bit), JPEG Lossless, JPEG-LS (lossless and near-lossless) | yes | as Explicit VR Little Endian |

A volume file may also be packed with bzip2 (`.bz2`) or zstd (`.zst`), and an AFNI BRIK with `compress` (`.Z`). A DICOM
file's pixels may be of 1, 8, 16, 32 or 64 bits, or floating-point (Float and Double Float Pixel Data).

DICOM files compressed with JPEG 2000 are refused with an error that says so. Voxel values are the file's after
its rescale slope and intercept, as float32. A written label map keeps the image's affine and header, so a
viewer overlays it on the scan.

## Arrays and geometry

| Read with | `array` |
| --- | --- |
| `read_image` | `(n_slices, channels, height, width)` float32 |
| `read_mask` | `(n_slices, height, width)`, the file's integer labels |
| `read_pairs` | `X` as `read_image` (every image's slices in order); `masks` `(n_slices, classes, height, width)` float32 |

Element `[k, c, a, b]` is voxel `(a, b)` of slice `k`, with `a` and `b` the two in-plane voxel axes in the
file's own order (for DICOM, the row and the column). No axis is flipped or reordered within a slice, so the
file's affine applies unchanged.

- **NIfTI.** `slice_axis` (default 2, the third voxel axis) chooses the axis the slices are taken along. A 4-D
  file gives its fourth axis as channels. Values are the file's values after its `scl_slope` and
  `scl_inter`.
- **DICOM.** The files of one series are put in order of their position along the slice normal, and each
  slice's `RescaleSlope` and `RescaleIntercept` are applied. Files of more than one series are refused. Each
  file must hold one 2-D image.

Each `MedicalImage` also carries `affine` (voxel to world, in millimetres: RAS+ for NIfTI, the patient's LPS
for DICOM), `spacing` (voxel size along the file's three voxel axes), `orientation` (for example
`('R', 'A', 'S')`), `slice_axis`, `format`, and the NIfTI `header` or the DICOM `datasets` in array order.

## Resample to a common spacing

Scans arrive with different voxel sizes. `mojolearn.image.resample_to_spacing` resamples a volume to a new
spacing as nnU-Net prepares its data: a B-spline of `order` in the plane and, when the slices are much
thicker than the pixels, a separate `order_z` along the slice axis. Label maps (`is_seg=True`) are
resampled one class at a time, so no label is invented between two others.

```python
import numpy as np
import mojolearn

ct = np.random.default_rng(0).random((1, 40, 64, 64), dtype=np.float32)      # (channels, z, y, x)
iso = mojolearn.image.resample_to_spacing(ct, (5.0, 0.8, 0.8), (1.0, 1.0, 1.0), channel_axis=0)
print(iso.shape)                                                             # (1, 200, 51, 51)
```

`mojolearn.image` also has `resize` and `rescale` (scikit-image's, or Pillow's with `convention="pil"`).
`mojolearn.ndimage` has SciPy's names, parameters and boundary modes: `zoom`, `shift`, `rotate`,
`map_coordinates`, `affine_transform` and the spline filters; Gaussian, mean, minimum, maximum, median and
other window filters; Fourier filters; binary and grey morphology; and distance transforms.

```python
smooth = mojolearn.ndimage.gaussian_filter(ct[0], sigma=(0.5, 1.0, 1.0))
mask = mojolearn.ndimage.binary_opening(smooth > 0.6)
depth = mojolearn.ndimage.distance_transform_edt(mask, sampling=(5.0, 0.8, 0.8))
```

## Volumes

`UNet(in_channels, out_channels, (depth, height, width))` builds the 3-D U-Net of whole volumes, with 3-D
convolutions, poolings and upsamplings; every axis must be a multiple of `2 ** depth`. The 3-D layers are
also available on their own for `Sequential` models: `Conv3d`, `ConvTranspose3d` and `Upsample` (see
[Neural networks](neural_networks.md)).

```python
volumes = np.random.default_rng(0).random((4, 1, 16, 32, 32), dtype=np.float32)
masks = np.zeros((4, 2, 16, 32, 32), np.float32)
masks[:, 1] = volumes[:, 0] > 0.5
masks[:, 0] = 1 - masks[:, 1]

model = mojolearn.UNet(1, 2, (16, 32, 32), depth=2, base_channels=8, norm="instance")
model = model.configure(mojolearn.nn.DiceCELoss(), mojolearn.optim.Adam(lr=1e-3))
model = model.fit(volumes, masks, epochs=2, batch_size=2, seed=0)
```

## Masks and labels

- `one_hot(labels, classes)` turns a label map into one channel per class, the masks that a `UNet` fit with
  `loss="dice"` or `loss="dice_ce"` takes. Labels must be integers from `0` to `classes - 1`. A label map
  stored as floating-point values is refused: save it with an integer data type.
- `predict_labels(model, X)` returns the class with the largest logit at every pixel, as int32. Among equal
  logits, the lowest class wins.
- `write_nifti(labels, like, path, dtype="uint8")` writes the labels with the image's affine and header. Use
  `dtype="int16"` for more than 255 classes.
- `write_dicom(labels, like, directory)` writes one file per slice in a new series of derived images. Each file
  keeps the source slice's patient, study, frame of reference, position, orientation and pixel spacing, and
  references the source image. Pixel values are the labels as 16-bit unsigned integers.
- `write_mask` calls the writer that matches the image's format.

## What to do before reading

The adapter only reads and writes files. Run these steps with the tools named here:

- Reorient a scan to a standard frame with `nibabel.as_closest_canonical` before `read_image`.
- Scale intensities over the whole training set with `mojolearn.StandardScaler` or `mojolearn.MinMaxScaler`
  fitted on `X.reshape(-1, 1)` (one feature: every voxel value), and give the result the shape of `X` again.
