# SPDX-License-Identifier: Apache-2.0
"""Boundary tests of the medical image front-end (mojolearn.adapters.medimage).

The files are tiny synthetic NIfTI and DICOM files written in the test by nibabel and pydicom themselves. Expected
arrays are the written values in another axis order (a transpose, no arithmetic) or literals; the one-hot and
argmax results are literals. The adapter computes nothing: these tests check the layout, the metadata kept, the
refusals, and that a written mask reads back with the source's geometry.
"""
import os

import pytest

np = pytest.importorskip("numpy")
# optional framework interoperability (the opt-in medical-image adapter's file formats), not numeric oracles
nib = pytest.importorskip("nibabel")
pydicom = pytest.importorskip("pydicom")

from pydicom.dataset import Dataset, FileMetaDataset  # noqa: E402
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid  # noqa: E402

from mojolearn.adapters import medimage  # noqa: E402

AFFINE = np.diag([0.5, 0.75, 2.0, 1.0])


def nifti(path, data, slope=None, inter=None):
    img = nib.Nifti1Image(data, AFFINE)
    if slope is not None:
        img.header.set_slope_inter(slope, inter)
    img.to_filename(str(path))
    return str(path)


def dicom_series(directory, planes, positions, slope=1.0, intercept=0.0):
    """One CT slice file per plane (int16), the files named in the order given; positions are z in mm."""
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
        ds.WindowCenter, ds.WindowWidth = 40, 400
        ds.set_pixel_data(np.asarray(plane, dtype=np.int16), "MONOCHROME2", 16)
        path = os.path.join(directory, f"slice{k}.dcm")
        ds.save_as(path, enforce_file_format=True)
        paths.append(path)
    return paths


VOLUME = np.arange(24, dtype=np.int16).reshape(2, 3, 4)


# ---------------------------------------------------------------------------- NIfTI

def test_a_nifti_volume_reads_as_slices_channels_first(tmp_path):
    img = medimage.read_image(nifti(tmp_path / "a.nii.gz", VOLUME))
    assert img.array.shape == (4, 1, 2, 3) and img.array.dtype == np.float32 and img.array.flags.c_contiguous
    assert np.array_equal(img.array[:, 0], VOLUME.transpose(2, 0, 1))
    assert img.format == "nifti" and img.slice_axis == 2
    assert img.spacing == (0.5, 0.75, 2.0) and img.orientation == ("R", "A", "S")
    assert np.array_equal(img.affine, AFFINE) and img.datasets == ()


def test_the_slice_axis_picks_the_voxel_axis(tmp_path):
    path = nifti(tmp_path / "a.nii", VOLUME)
    first = medimage.read_image(path, slice_axis=0)
    assert first.array.shape == (2, 1, 3, 4) and np.array_equal(first.array[:, 0], VOLUME)
    middle = medimage.read_image(path, slice_axis=1)
    assert middle.array.shape == (3, 1, 2, 4) and np.array_equal(middle.array[:, 0], VOLUME.transpose(1, 0, 2))
    for bad in (3, -4, 1.0, True, "2"):
        with pytest.raises(ValueError, match="slice_axis"):
            medimage.read_image(path, slice_axis=bad)


def test_a_4d_nifti_gives_its_last_axis_as_channels(tmp_path):
    data = np.arange(48, dtype=np.int16).reshape(2, 3, 4, 2)
    img = medimage.read_image(nifti(tmp_path / "c.nii.gz", data))
    assert img.array.shape == (4, 2, 2, 3)
    assert np.array_equal(img.array, data.transpose(2, 3, 0, 1))


def test_the_file_scaling_is_the_readers(tmp_path):
    data = np.array([[[0], [1]], [[2], [3]]], dtype=np.int16)
    img = medimage.read_image(nifti(tmp_path / "s.nii", data, slope=2.0, inter=-10.0))
    assert np.array_equal(img.array[0, 0], np.array([[-10.0, -8.0], [-6.0, -4.0]], dtype=np.float32))


def test_a_mask_keeps_its_integer_labels(tmp_path):
    labels = np.array([[[0, 1], [2, 1]], [[1, 1], [0, 2]]], dtype=np.uint8)
    mask = medimage.read_mask(nifti(tmp_path / "m.nii.gz", labels), slice_axis=0)
    assert mask.array.dtype == np.uint8 and mask.array.shape == (2, 2, 2)
    assert np.array_equal(mask.array, labels)


def test_a_mask_written_back_lines_up_with_its_image(tmp_path):
    labels = (np.arange(24, dtype=np.int32) % 3).reshape(2, 3, 4)
    image = medimage.read_image(nifti(tmp_path / "img.nii.gz", VOLUME))
    slices = medimage.read_mask(nifti(tmp_path / "lab.nii.gz", labels)).array
    out = medimage.write_nifti(slices, image, tmp_path / "out.nii.gz")
    back = nib.load(out)
    assert np.array_equal(np.asanyarray(back.dataobj), labels)
    assert back.get_data_dtype() == np.uint8
    assert np.array_equal(back.affine, AFFINE) and back.header.get_zooms()[:3] == (0.5, 0.75, 2.0)
    # (n, 1, h, w) is accepted too; a wrong shape is refused
    medimage.write_mask(slices[:, None], image, tmp_path / "out2.nii.gz")
    with pytest.raises(ValueError, match="do not match"):
        medimage.write_nifti(slices[:, :1], image, tmp_path / "bad.nii.gz")  # (4, 1, 3) against (4, 2, 3)
    with pytest.raises(ValueError, match="DICOM"):
        medimage.write_dicom(slices, image, tmp_path / "d")


# ---------------------------------------------------------------------------- DICOM

def test_a_dicom_series_reads_in_slice_order(tmp_path):
    planes = [np.full((2, 3), v, dtype=np.int16) for v in (30, 10, 20)]
    paths = dicom_series(tmp_path / "ct", planes, positions=[4.0, 0.0, 2.0])
    for source in (tmp_path / "ct", paths, [paths[2], paths[0], paths[1]]):
        img = medimage.read_image(source)
        assert img.array.shape == (3, 1, 2, 3) and img.array.dtype == np.float32
        assert img.format == "dicom" and img.header is None and len(img.datasets) == 3
        z = [float(ds.ImagePositionPatient[2]) for ds in img.datasets]
        assert z in ([0.0, 2.0, 4.0], [4.0, 2.0, 0.0])  # nibabel's order along the slice normal
        for k, ds in enumerate(img.datasets):
            assert np.array_equal(img.array[k, 0], ds.pixel_array)
        assert img.spacing == (0.5, 0.75, 2.0)


def test_the_dicom_rescale_is_the_readers(tmp_path):
    dicom_series(tmp_path / "ct", [np.array([[0, 1], [2, 3]])], positions=[0.0], slope=2.0, intercept=-10.0)
    img = medimage.read_image(tmp_path / "ct")
    assert np.array_equal(img.array[0, 0], np.array([[-10.0, -8.0], [-6.0, -4.0]], dtype=np.float32))


def test_files_of_two_series_are_refused(tmp_path):
    a = dicom_series(tmp_path / "a", [np.zeros((2, 2))], positions=[0.0])
    b = dicom_series(tmp_path / "b", [np.zeros((2, 2))], positions=[2.0])
    with pytest.raises(ValueError, match="more than one series"):
        medimage.read_image(a + b)


def test_a_dicom_mask_is_written_as_a_derived_series(tmp_path):
    planes = [np.full((2, 3), v, dtype=np.int16) for v in (30, 10, 20)]
    dicom_series(tmp_path / "ct", planes, positions=[4.0, 0.0, 2.0], slope=1.0, intercept=-1024.0)
    image = medimage.read_image(tmp_path / "ct")
    labels = np.array([[[0, 1, 2], [2, 1, 0]], [[1, 1, 1], [0, 0, 0]], [[2, 2, 2], [1, 1, 1]]], dtype=np.int32)
    written = medimage.write_mask(labels, image, tmp_path / "seg")
    assert len(written) == 3
    for k, path in enumerate(written):
        ds, src = pydicom.dcmread(path), image.datasets[k]
        assert np.array_equal(ds.pixel_array, labels[k]) and ds.pixel_array.dtype == np.uint16
        assert ds.ImagePositionPatient == src.ImagePositionPatient
        assert ds.ImageOrientationPatient == src.ImageOrientationPatient and ds.PixelSpacing == src.PixelSpacing
        assert ds.FrameOfReferenceUID == src.FrameOfReferenceUID and ds.StudyInstanceUID == src.StudyInstanceUID
        assert ds.SeriesInstanceUID != src.SeriesInstanceUID and ds.SOPInstanceUID != src.SOPInstanceUID
        assert ds.SourceImageSequence[0].ReferencedSOPInstanceUID == src.SOPInstanceUID
        assert (ds.RescaleSlope, ds.RescaleIntercept) == (1, 0) and "WindowCenter" not in ds
    # the written series reads back as a mask in the same order
    again = medimage.read_mask(tmp_path / "seg")
    assert np.array_equal(again.array, labels)
    with pytest.raises(ValueError, match="do not match"):
        medimage.write_dicom(labels[:2], image, tmp_path / "bad")
    with pytest.raises(ValueError, match="NIfTI"):
        medimage.write_nifti(labels, image, tmp_path / "x.nii.gz")


# ---------------------------------------------------------------------------- labels <-> channels (native ops)

def test_one_hot_gives_one_channel_per_class():
    labels = np.array([[[0, 1], [2, 1]]], dtype=np.uint8)
    out = medimage.one_hot(labels, 3)
    assert out.shape == (1, 3, 2, 2) and out.dtype == np.float32
    assert np.array_equal(out, np.array([[[[1, 0], [0, 0]], [[0, 1], [0, 1]], [[0, 0], [1, 0]]]], dtype=np.float32))


def test_one_hot_refuses_labels_it_cannot_place():
    with pytest.raises(TypeError, match="integers"):
        medimage.one_hot(np.zeros((1, 2, 2), dtype=np.float32), 2)
    with pytest.raises(Exception, match="outside"):
        medimage.one_hot(np.array([[[0, 3]]], dtype=np.int16), 3)


def test_predict_labels_is_one_call_of_the_models_native_label_predict():
    # the adapter computes nothing: one call of the model's per-pixel label predict, its result returned as is
    # (the argmax itself, first maximum wins, is the native OUT_SEG_ARGMAX predict of autograd/model.mojo)
    calls = []
    labels = np.array([[[1, 0, 0]]], dtype=np.int32)

    class Model:
        def _predict_labels(self, X, dtype):
            calls.append((X, dtype))
            return labels

        def predict(self, X):
            raise AssertionError("predict_labels must not download the logits")
    X = np.zeros((1, 1, 1, 3), dtype=np.float32)
    assert medimage.predict_labels(Model(), X) is labels
    assert len(calls) == 1 and calls[0][0] is X and calls[0][1] == "float32"
    # fp16-infer-2: dtype is handed to the same one call
    assert medimage.predict_labels(Model(), X, dtype="float16") is labels
    assert len(calls) == 2 and calls[1][0] is X and calls[1][1] == "float16"


def test_predict_labels_of_a_fitted_unet_takes_the_largest_logit():
    import mojolearn
    X = np.random.default_rng(0).standard_normal((2, 1, 8, 8)).astype(np.float32)
    masks = medimage.one_hot((X[:, 0] > 0).astype(np.int32), 2)
    # UNet returns a Sequential, which is compiled before fit (_x_sequence_unet.py docstring)
    model = mojolearn.UNet(1, 2, 8, depth=1, base_channels=4).compile(loss="dice_ce", optimizer="adam", lr=1e-3)
    model = model.fit(X, masks, epochs=1, batch_size=2, seed=0)
    labels = medimage.predict_labels(model, X)
    logits = model.predict(X).reshape(2, 2, 8, 8)  # the test's oracle only
    assert labels.dtype == np.int32 and labels.shape == (2, 8, 8)
    assert np.array_equal(labels, np.argmax(logits, axis=1).astype(np.int32))
    rows = np.zeros((4, 3), dtype=np.float32)
    mlp = mojolearn.Sequential().linear(2).compile(loss="mse").fit(rows, np.zeros((4, 2), dtype=np.float32),
                                                                     epochs=1, batch_size=4, seed=0)
    with pytest.raises(ValueError, match="segmentation model"):
        medimage.predict_labels(mlp, rows)


def test_read_pairs_gives_the_fit_arrays(tmp_path):
    labels = (np.arange(24, dtype=np.uint8) % 2).reshape(2, 3, 4)
    images = [nifti(tmp_path / "i1.nii.gz", VOLUME), nifti(tmp_path / "i2.nii.gz", VOLUME)]
    masks = [nifti(tmp_path / "m1.nii.gz", labels), nifti(tmp_path / "m2.nii.gz", labels)]
    X, Y = medimage.read_pairs(images, masks, classes=2)
    assert X.shape == (8, 1, 2, 3) and Y.shape == (8, 2, 2, 3) and Y.dtype == np.float32
    assert np.array_equal(Y[:4], medimage.one_hot(labels.transpose(2, 0, 1), 2))
    one_x, one_y = medimage.read_pairs(images[0], masks[0], classes=2)
    assert np.array_equal(one_x, X[:4]) and np.array_equal(one_y, Y[:4])
    with pytest.raises(ValueError, match="one mask per image"):
        medimage.read_pairs(images, masks[:1], classes=2)
    other = nifti(tmp_path / "small.nii.gz", labels[:, :2])
    with pytest.raises(ValueError, match="slices of shape"):
        medimage.read_pairs(images[0], other, classes=2)


def test_importing_mojolearn_does_not_import_the_readers():
    import subprocess
    import sys
    code = ("import sys, mojolearn; "
            "print(any(m in sys.modules for m in ('nibabel', 'pydicom', 'mojolearn.adapters.medimage')))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "False"
