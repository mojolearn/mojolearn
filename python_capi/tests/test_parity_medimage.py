# SPDX-License-Identifier: Apache-2.0
"""The medical image readers and writers (`adapters.medimage`) and the segmentation metrics (`medimg`) at the Python
boundary (audit parity-tests E, chunk 4): what the old package's bindings/mojolearn/tests/test_medimage_adapter.py
and test_medimg_metrics.py (last at e8b04101e1^) checked there and no current file did.

Already covered elsewhere and not repeated: the NIfTI read (slices channels first, scl_slope / scl_inter, affine,
zooms, RAS), a label map written back with the image's geometry, the DICOM series order and the derived series it
writes (src/checks/native_tests/medimage_formats_check.mojo test_nifti_scaled_read, test_nifti_mask_write_gzip,
test_dicom_series_read_write); one_hot's values and its 'outside' refusal (the conformance replay of
adapters.medimage.one_hot, src/capi/tests/function_conformance_core_formats.json); the overlap counts, Dice,
Hausdorff of shifted squares and the average surface distance (src/medimg/checks/seg_suite.mojo through
src/checks/native_tests/medimg_seg.mojo); IoU, volume similarity, sensitivity and the keyword refusals (the
conformance replay of medimg.*).

Here: slice_axis and its refusal, a 4-D NIfTI's channels, a uint8 mask's labels, the writers' shape and format
refusals, the DICOM rescale, two series refused, predict_labels of a fitted UNet (each label is a channel of largest
logit) and its refusal for a model that is not a segmentation model, read_pairs and its refusals, importing the
package imports no reader library; the metrics' returned shapes and dtype, the empty rules, the confusion-matrix
metrics on the old test's table (hand-derived rationals of its counts), device= and an empty table, the surface
relations of a 3-D anisotropic pair (percentile 100 is the Hausdorff distance, the directed distance is at most the
symmetric one, the symmetric average lies between the two directed averages), the empty-surface rules, an input left
unmodified, and the refusals. Input files are written by nibabel and pydicom themselves (test tooling); expected
arrays are the written values in another axis order or literals (no NumPy math). The old test's mock of a model's
`_predict_labels` door is not a mechanism of the core (predict_labels is the model's own core method) and is not
ported.

PARALLEL PLAN: every test is independent (its own files under its own tmp_path, its own models), so
`pytest -n <cores>` splits them over every core."""
import os
import subprocess
import sys

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

medimage = ml.adapters.medimage
medimg = ml.medimg

AFFINE = np.diag([0.5, 0.75, 2.0, 1.0])
VOLUME = np.arange(24, dtype=np.int16).reshape(2, 3, 4)


def _nib():
    return pytest.importorskip("nibabel")


def nifti(path, data, slope=None, inter=None):
    nib = _nib()
    img = nib.Nifti1Image(data, AFFINE)
    if slope is not None:
        img.header.set_slope_inter(slope, inter)
    img.to_filename(str(path))
    return str(path)


def dicom_series(directory, planes, positions, slope=1.0, intercept=0.0):
    """One CT slice file per plane (int16), the files named in the order given; positions are z in mm."""
    pytest.importorskip("pydicom")
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid
    os.makedirs(directory, exist_ok=True)
    study, series, frame = generate_uid(), generate_uid(), generate_uid()
    paths = []
    for k, (plane, z) in enumerate(zip(planes, positions)):
        ds = Dataset()
        ds.file_meta = FileMetaDataset()
        ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds.SOPClassUID, ds.SOPInstanceUID = CTImageStorage, generate_uid()
        ds.StudyInstanceUID, ds.SeriesInstanceUID, ds.FrameOfReferenceUID = study, series, frame
        ds.Modality, ds.PatientID, ds.SeriesNumber, ds.InstanceNumber = "CT", "synthetic", 1, k + 1
        ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
        ds.ImagePositionPatient = [0.0, 0.0, z]
        ds.PixelSpacing, ds.SliceThickness = [0.5, 0.75], 2.0
        ds.RescaleSlope, ds.RescaleIntercept = slope, intercept
        ds.set_pixel_data(np.asarray(plane, dtype=np.int16), "MONOCHROME2", 16)
        path = os.path.join(directory, f"slice{k}.dcm")
        ds.save_as(path, enforce_file_format=True)
        paths.append(path)
    return paths


def _a(x):
    return np.asarray(x)


# ================================================================ adapters.medimage


def test_the_slice_axis_picks_the_voxel_axis(tmp_path):
    path = nifti(tmp_path / "a.nii", VOLUME)
    first = medimage.read_image(path, slice_axis=0)
    assert _a(first.array).shape == (2, 1, 3, 4) and np.array_equal(_a(first.array)[:, 0], VOLUME)
    middle = medimage.read_image(path, slice_axis=1)
    assert _a(middle.array).shape == (3, 1, 2, 4)
    assert np.array_equal(_a(middle.array)[:, 0], VOLUME.transpose(1, 0, 2))
    for bad in (3, -4):
        with pytest.raises(ValueError, match="slice_axis"):
            medimage.read_image(path, slice_axis=bad)
    for bad in (1.0, True, "2"):
        with pytest.raises((ValueError, TypeError), match="slice_axis"):
            medimage.read_image(path, slice_axis=bad)


def test_a_4d_nifti_gives_its_last_axis_as_channels(tmp_path):
    data = np.arange(48, dtype=np.int16).reshape(2, 3, 4, 2)
    img = medimage.read_image(nifti(tmp_path / "c.nii.gz", data))
    assert _a(img.array).shape == (4, 2, 2, 3)
    assert np.array_equal(_a(img.array), data.transpose(2, 3, 0, 1))


def test_a_mask_keeps_its_integer_labels(tmp_path):
    labels = np.array([[[0, 1], [2, 1]], [[1, 1], [0, 2]]], dtype=np.uint8)
    mask = medimage.read_mask(nifti(tmp_path / "m.nii.gz", labels), slice_axis=0)
    array = _a(mask.array)
    assert array.dtype.kind in "iu" and array.shape == (2, 2, 2)
    assert np.array_equal(array, labels)


def test_the_writers_refuse_a_wrong_shape_or_format(tmp_path):
    labels = (np.arange(24, dtype=np.int32) % 3).reshape(2, 3, 4)
    image = medimage.read_image(nifti(tmp_path / "img.nii.gz", VOLUME))
    slices = _a(medimage.read_mask(nifti(tmp_path / "lab.nii.gz", labels)).array)
    medimage.write_mask(slices[:, None], image, str(tmp_path / "out2.nii.gz"))  # (n, 1, h, w) is accepted
    with pytest.raises(ValueError, match="do not match"):
        medimage.write_nifti(slices[:, :1], image, str(tmp_path / "bad.nii.gz"))  # (4, 1, 3) against (4, 2, 3)
    with pytest.raises(ValueError, match="DICOM"):
        medimage.write_dicom(slices, image, str(tmp_path / "d"))


def test_the_dicom_rescale_is_the_readers(tmp_path):
    dicom_series(tmp_path / "ct", [np.array([[0, 1], [2, 3]])], positions=[0.0], slope=2.0, intercept=-10.0)
    img = medimage.read_image(str(tmp_path / "ct"))
    assert np.array_equal(_a(img.array)[0, 0], np.array([[-10.0, -8.0], [-6.0, -4.0]], dtype=np.float32))


def test_files_of_two_series_are_refused(tmp_path):
    a = dicom_series(tmp_path / "a", [np.zeros((2, 2))], positions=[0.0])
    b = dicom_series(tmp_path / "b", [np.zeros((2, 2))], positions=[2.0])
    with pytest.raises(ValueError, match="more than one series"):
        medimage.read_image(a + b)


def test_the_dicom_writers_refuse_a_wrong_shape_or_format(tmp_path):
    planes = [np.full((2, 3), v, dtype=np.int16) for v in (30, 10, 20)]
    dicom_series(tmp_path / "ct", planes, positions=[4.0, 0.0, 2.0], slope=1.0, intercept=-1024.0)
    image = medimage.read_image(str(tmp_path / "ct"))
    labels = np.array([[[0, 1, 2], [2, 1, 0]], [[1, 1, 1], [0, 0, 0]], [[2, 2, 2], [1, 1, 1]]], dtype=np.int32)
    with pytest.raises(ValueError, match="do not match"):
        medimage.write_dicom(labels[:2], image, str(tmp_path / "bad"))
    with pytest.raises(ValueError, match="NIfTI"):
        medimage.write_nifti(labels, image, str(tmp_path / "x.nii.gz"))


def test_predict_labels_of_a_fitted_unet_takes_a_largest_logit():
    X = np.random.default_rng(0).standard_normal((2, 1, 8, 8)).astype(np.float32)
    masks = np.asarray(medimage.one_hot((X[:, 0] > 0).astype(np.int32), 2))
    model = ml.UNet(1, 2, 8, depth=1, base_channels=4).compile(loss="dice_ce", optimizer="adam", lr=1e-3)
    model = model.fit(X, masks, epochs=1, batch_size=2, seed=0)
    labels = _a(model.predict_labels(X))
    logits = _a(model.predict(X)).reshape(2, 2, 8, 8)
    assert labels.dtype == np.int32 and labels.shape == (2, 8, 8)
    for i in range(2):  # every pixel: its label is a channel whose logit no other channel exceeds
        for r in range(8):
            for c in range(8):
                k = int(labels[i, r, c])
                assert 0 <= k < 2
                assert all(logits[i, k, r, c] >= logits[i, j, r, c] for j in range(2))
    rows = np.zeros((4, 3), dtype=np.float32)
    mlp = ml.Sequential().linear(2).compile(loss="mse").fit(rows, np.zeros((4, 2), dtype=np.float32),
                                                            epochs=1, batch_size=4, seed=0)
    with pytest.raises(ValueError, match="segmentation model"):
        mlp.predict_labels(rows)


def _pairs(result):
    if hasattr(result, "X"):
        return result.X, result.masks
    if hasattr(result, "keys"):
        return result["X"], result["masks"]
    first, second = result
    return first, second


def test_read_pairs_gives_the_fit_arrays(tmp_path):
    labels = (np.arange(24, dtype=np.uint8) % 2).reshape(2, 3, 4)
    images = [nifti(tmp_path / "i1.nii.gz", VOLUME), nifti(tmp_path / "i2.nii.gz", VOLUME)]
    masks = [nifti(tmp_path / "m1.nii.gz", labels), nifti(tmp_path / "m2.nii.gz", labels)]
    X, Y = (_a(v) for v in _pairs(medimage.read_pairs(images, masks, classes=2)))
    assert X.shape == (8, 1, 2, 3) and Y.shape == (8, 2, 2, 3) and Y.dtype == np.float32
    assert np.array_equal(Y[:4], _a(medimage.one_hot(labels.transpose(2, 0, 1), 2)))
    one_x, one_y = (_a(v) for v in _pairs(medimage.read_pairs(images[0], masks[0], classes=2)))
    assert np.array_equal(one_x, X[:4]) and np.array_equal(one_y, Y[:4])
    with pytest.raises(ValueError, match="one mask per image"):
        medimage.read_pairs(images, masks[:1], classes=2)
    other = nifti(tmp_path / "small.nii.gz", labels[:, :2])
    with pytest.raises(ValueError, match="slices of shape"):
        medimage.read_pairs(images[0], other, classes=2)


def test_importing_the_package_does_not_import_the_readers():
    root = os.path.dirname(os.path.dirname(os.path.abspath(ml.__file__)))
    code = ("import sys; import %s; "
            "print(any(m in sys.modules for m in ('nibabel', 'pydicom')))" % ml.__name__)
    env = dict(os.environ, PYTHONPATH=root + os.pathsep + os.environ.get("PYTHONPATH", ""))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, env=env).stdout
    assert out.strip() == "False"


# ================================================================ medimg metrics


@pytest.fixture
def pair():
    rng = np.random.default_rng(0)
    y = medimage.one_hot(rng.integers(0, 3, size=(2, 9, 8)).astype(np.int64), 3)
    p = medimage.one_hot(rng.integers(0, 3, size=(2, 9, 8)).astype(np.int64), 3)
    return np.ascontiguousarray(_a(p), dtype=np.float32), np.ascontiguousarray(_a(y), dtype=np.float32)


def test_returns_float32_batch_by_channel(pair):
    p, y = pair
    assert p.shape == (2, 3, 9, 8)
    out = _a(medimg.compute_dice(p, y))
    assert out.shape == (2, 3) and out.dtype == np.float32
    assert _a(medimg.compute_dice(p, y, include_background=False)).shape == (2, 2)
    assert _a(medimg.get_confusion_matrix(p, y)).shape == (2, 3, 4)


def test_empty_rules():
    y = np.zeros((1, 2, 4, 4), np.float32)
    p = np.zeros_like(y)
    p[0, 1, 0, 0] = 1
    assert np.isnan(_a(medimg.compute_dice(y, y))[0, 1])
    assert _a(medimg.compute_dice(y, y, ignore_empty=False))[0, 1] == 1.0
    assert _a(medimg.compute_dice(p, y, ignore_empty=False))[0, 1] == 0.0
    assert _a(medimg.compute_iou(y, y, ignore_empty=False))[0, 1] == 1.0
    assert np.isnan(_a(medimg.compute_volume_similarity(y, y))[0, 1])


def test_confusion_matrix_metric_values():
    # the old test's table tp 8, fp 2, tn 85, fn 5: each metric's rational of these counts, written by hand
    cm = np.array([[[8.0, 2.0, 85.0, 5.0]]], np.float32)
    want = {
        "sensitivity": 8 / 13, "specificity": 85 / 87, "precision": 8 / 10, "NPV": 85 / 90, "miss rate": 5 / 13,
        "fall_out": 2 / 87, "fdr": 2 / 10, "for": 5 / 90, "threat score": 8 / 15, "accuracy": 93 / 100,
        "f1": 16 / 23, "balanced accuracy": (8 / 13 + 85 / 87) / 2,
        "mcc": 670 / 1017900 ** 0.5,  # (8 * 85 - 2 * 5) / sqrt(10 * 13 * 87 * 90)
        "informedness": 8 / 13 + 85 / 87 - 1,
    }
    for name, value in want.items():
        got = float(_a(medimg.compute_confusion_matrix_metric(name, cm)).reshape(-1)[0])
        assert got == pytest.approx(value, rel=2e-6), name
    zero = np.zeros((1, 4), np.float32)
    assert np.isnan(_a(medimg.compute_confusion_matrix_metric("sensitivity", zero))[0])
    with pytest.raises(NotImplementedError):
        medimg.compute_confusion_matrix_metric("auc", cm)
    with pytest.raises(ValueError):
        medimg.compute_confusion_matrix_metric("tpr", np.zeros((2, 3), np.float32))


def test_confusion_matrix_metric_device_and_empty_table():
    cm = np.array([[[8.0, 2.0, 85.0, 5.0], [0.0, 0.0, 3.0, 1.0]]], np.float32)
    here = _a(medimg.compute_confusion_matrix_metric("mcc", cm))
    named = _a(medimg.compute_confusion_matrix_metric("mcc", cm, device=ml.column()["device"]))
    assert here.shape == (1, 2) and here.tobytes() == named.tobytes()
    with pytest.raises(ValueError):
        medimg.compute_confusion_matrix_metric("tpr", cm, device="tpu")
    assert _a(medimg.compute_confusion_matrix_metric("tpr", np.zeros((0, 4), np.float32))).shape == (0,)


def _square(shape, lo, hi):
    y = np.zeros((1, 2) + shape, np.float32)
    y[(0, 1) + tuple(slice(a, b) for a, b in zip(lo, hi))] = 1
    y[0, 0] = 1 - y[0, 1]
    return y


def test_surface_relations_of_a_3d_anisotropic_pair():
    rng = np.random.default_rng(3)
    lab_p = (rng.random((1, 7, 6, 5)) > 0.5).astype(np.int64)
    lab_y = (rng.random((1, 7, 6, 5)) > 0.5).astype(np.int64)
    p = np.ascontiguousarray(_a(medimage.one_hot(lab_p, 2)), dtype=np.float32)
    y = np.ascontiguousarray(_a(medimage.one_hot(lab_y, 2)), dtype=np.float32)
    sp = (1.5, 1.0, 0.7)
    hd = float(_a(medimg.compute_hausdorff_distance(p, y, spacing=sp))[0, 0])
    hd100 = float(_a(medimg.compute_hausdorff_distance(p, y, percentile=100, spacing=sp))[0, 0])
    hd95 = float(_a(medimg.compute_hausdorff_distance(p, y, percentile=95, spacing=sp))[0, 0])
    directed = float(_a(medimg.compute_hausdorff_distance(p, y, directed=True, spacing=sp))[0, 0])
    back = float(_a(medimg.compute_hausdorff_distance(y, p, directed=True, spacing=sp))[0, 0])
    assert hd100 == pytest.approx(hd, rel=1e-6)
    assert 0.0 <= hd95 <= hd and directed <= hd and back <= hd and hd == pytest.approx(max(directed, back), rel=1e-6)
    asd = float(_a(medimg.compute_average_surface_distance(p, y, spacing=sp))[0, 0])
    asd_back = float(_a(medimg.compute_average_surface_distance(y, p, spacing=sp))[0, 0])
    sym = float(_a(medimg.compute_average_surface_distance(p, y, symmetric=True, spacing=sp))[0, 0])
    assert min(asd, asd_back) - 1e-6 <= sym <= max(asd, asd_back) + 1e-6
    assert asd <= directed + 1e-6


def test_surface_empty_rules():
    y = _square((8, 8), (2, 2), (5, 5))
    e = y.copy()
    e[0, 1] = 0
    assert np.isinf(_a(medimg.compute_hausdorff_distance(e, y))[0, 0])
    assert np.isinf(_a(medimg.compute_average_surface_distance(e, y))[0, 0])
    assert np.isnan(_a(medimg.compute_hausdorff_distance(e, e))[0, 0])


def test_input_is_not_modified(pair):
    p, y = pair
    keep = p.copy()
    medimg.compute_hausdorff_distance(p, y, percentile=95)
    assert p.tobytes() == keep.tobytes()


def test_refusals(pair):
    p, y = pair
    with pytest.raises(ValueError, match="same shapes"):
        medimg.compute_dice(p, y[:, :2])
    with pytest.raises(ValueError, match="binarized"):
        medimg.compute_dice(p * 0.5, y)
    with pytest.raises(ValueError, match="binarized"):
        medimg.compute_hausdorff_distance(p * 2, y)
    with pytest.raises(ValueError):
        medimg.compute_dice(np.ascontiguousarray(p[:, :, 0, 0]), np.ascontiguousarray(y[:, :, 0, 0]))
    with pytest.raises(ValueError, match="two channels"):
        medimg.compute_hausdorff_distance(np.ascontiguousarray(p[:, :1]), np.ascontiguousarray(y[:, :1]))
    with pytest.raises(ValueError, match="between 0 and 100"):
        medimg.compute_hausdorff_distance(p, y, percentile=101)
    with pytest.raises(NotImplementedError):
        medimg.compute_hausdorff_distance(p, y, distance_metric="chessboard")
    with pytest.raises(ValueError, match="spacing"):
        medimg.compute_hausdorff_distance(p, y, spacing=(1.0, 1.0, 1.0))
    with pytest.raises(ValueError, match="positive"):
        medimg.compute_average_surface_distance(p, y, spacing=0.0)
    with pytest.raises(NotImplementedError):
        medimg.compute_dice(p, y, num_classes=3)
    with pytest.raises(TypeError):
        medimg.compute_dice(p, y, include_background="yes")
