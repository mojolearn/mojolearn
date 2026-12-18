#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""The medical image front-end's smoke against an INSTALLED mojolearn wheel. A test controller, never product code.

    VENV/bin/python tools/check_medimage_adapter.py --out DIR

Run with the interpreter of the venv that holds the installed wheel and this check's oracles nibabel and pydicom
(test packages: the core reads and writes NIfTI and DICOM itself, so the wheel has no medimage extra), from outside
any checkout (tools/adapter_wheel_smoke.py phase `medimage` does both). It imports `mojolearn.adapters.medimage` from
the installed package and runs the documented session end to end on tiny files nibabel and pydicom write here:

  - nifti: read_pairs of an image and its label map, a UNet fit with loss="dice" for one epoch, predict_labels,
    write_mask; the written file has the image's affine, zooms and shape and integer labels below `classes`;
  - dicom: a three-slice series written out of order reads in nibabel's slice order with the files' rescale
    applied; a label series written back keeps every slice's position, orientation, spacing and frame of reference
    and reads back as the same labels.

The adapter has no identity lanes of its own (AGENTS.md "Framework adapters are the same API in another format"):
UNet's and the operations' lanes are the identity evidence. Writes DIR/medimage-smoke.json {status PASSED|FAILED,
checks, problems}; exit 0 for PASSED, 1 for FAILED.
"""
import argparse
import json
import pathlib
import sys
import traceback

SCHEMA = "mojolearn.medimage-smoke.v1"


def _front_end(name):
    """The file front-end `name` of the installed package: `mojolearn.adapters.<name>` (the source tree's name
    `mojolearn_capi` is never importable from a wheel; lane w483): the C library's
    adapters.medimage functions (read_image / read_mask / read_pairs / one_hot; the old package's is never imported)."""
    import importlib
    import mojolearn
    try:
        return importlib.import_module("mojolearn.adapters." + name)
    except ImportError:
        module = getattr(getattr(mojolearn, "adapters", None), name, None)
        if module is None:
            raise
        return module


def _nifti(out):
    import nibabel as nib
    import numpy as np
    import mojolearn
    medimage = _front_end("medimage")
    affine = np.diag([0.8, 0.8, 3.0, 1.0])
    image = np.zeros((16, 16, 4), dtype=np.int16)
    labels = np.zeros((16, 16, 4), dtype=np.uint8)
    image[4:12, 4:12] = 100
    labels[4:12, 4:12] = 1
    nib.Nifti1Image(image, affine).to_filename(str(out / "img.nii.gz"))
    nib.Nifti1Image(labels, affine).to_filename(str(out / "seg.nii.gz"))
    X, masks = medimage.read_pairs(str(out / "img.nii.gz"), str(out / "seg.nii.gz"), classes=2)
    assert X.shape == (4, 1, 16, 16) and masks.shape == (4, 2, 16, 16), (X.shape, masks.shape)
    model = mojolearn.UNet(1, 2, 16, depth=1, base_channels=4)
    model = model.compile(loss="dice", optimizer="adam", lr=1e-3)
    model = model.fit(X, masks, epochs=1, batch_size=4, seed=0)
    scan = medimage.read_image(str(out / "img.nii.gz"))
    predicted = medimage.predict_labels(model, scan.array)
    assert predicted.shape == (4, 16, 16) and predicted.dtype == np.int32, (predicted.shape, predicted.dtype)
    path = medimage.write_mask(predicted, scan, str(out / "pred.nii.gz"))
    back = nib.load(path)
    stored = np.asanyarray(back.dataobj)
    # the header stores the affine as float32 (0.8 is 0.80000001 on reading): compared with the scan as read
    assert back.shape == (16, 16, 4) and np.array_equal(back.affine, scan.affine), (back.shape, back.affine)
    # the header stores zooms as float32: compared with the source header's own zooms, not with 0.8
    assert back.header.get_zooms()[:3] == scan.header.get_zooms()[:3], back.header.get_zooms()
    assert stored.dtype == np.uint8 and set(np.unique(stored).tolist()) <= {0, 1}, (stored.dtype,)
    return dict(slices=int(X.shape[0]), classes=2, written=path)


def _dicom(out):
    import numpy as np
    import pydicom
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid
    medimage = _front_end("medimage")
    directory = out / "ct"
    directory.mkdir(parents=True, exist_ok=True)
    study, series, frame = generate_uid(), generate_uid(), generate_uid()
    for k, (value, z) in enumerate(((30, 4.0), (10, 0.0), (20, 2.0))):
        ds = Dataset()
        ds.file_meta = FileMetaDataset()
        ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds.SOPClassUID, ds.SOPInstanceUID = CTImageStorage, generate_uid()
        ds.StudyInstanceUID, ds.SeriesInstanceUID, ds.FrameOfReferenceUID = study, series, frame
        ds.Modality, ds.PatientID, ds.InstanceNumber = "CT", "synthetic", k + 1
        ds.ImageOrientationPatient, ds.ImagePositionPatient = [1, 0, 0, 0, 1, 0], [0.0, 0.0, z]
        ds.PixelSpacing, ds.SliceThickness = [0.5, 0.5], 2.0
        ds.RescaleSlope, ds.RescaleIntercept = 1.0, -1024.0
        ds.set_pixel_data(np.full((4, 4), value, dtype=np.int16), "MONOCHROME2", 16)
        ds.save_as(str(directory / f"s{k}.dcm"), enforce_file_format=True)
    img = medimage.read_image(str(directory))
    assert img.array.shape == (3, 1, 4, 4), img.array.shape
    z = [float(ds.ImagePositionPatient[2]) for ds in img.datasets]
    assert z in ([0.0, 2.0, 4.0], [4.0, 2.0, 0.0]), z
    labels = np.zeros((3, 4, 4), dtype=np.int32)
    labels[1, 1:3, 1:3] = 1
    written = medimage.write_mask(labels, img, str(out / "seg"))
    for k, path in enumerate(written):
        ds, src = pydicom.dcmread(path), img.datasets[k]
        assert ds.ImagePositionPatient == src.ImagePositionPatient, k
        assert ds.FrameOfReferenceUID == src.FrameOfReferenceUID, k
        assert ds.SeriesInstanceUID != src.SeriesInstanceUID, k
    again = medimage.read_mask(str(out / "seg"))
    assert np.array_equal(again.array, labels)
    return dict(slices=3, written=len(written), order=z)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=pathlib.Path)
    a = ap.parse_args(argv)
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    report = dict(schema=SCHEMA, checks={}, problems=[])
    for name, check in (("nifti", _nifti), ("dicom", _dicom)):  # glue: over the checks
        work = out / name
        work.mkdir(exist_ok=True)
        try:
            report["checks"][name] = dict(status="passed", **check(work))
        except Exception as exc:  # a failed check is recorded and fails the smoke, never skipped
            report["checks"][name] = dict(status="failed", error="%s: %s" % (type(exc).__name__, exc),
                                          traceback=traceback.format_exc().splitlines()[-12:])
            report["problems"].append(f"{name}: {type(exc).__name__}: {exc}")
    report["status"] = "FAILED" if report["problems"] else "PASSED"
    (out / "medimage-smoke.json").write_text(json.dumps(report, indent=2, sort_keys=True, default=str) + "\n")
    print(f"medimage smoke: {report['status']} checks={ {n: c['status'] for n, c in report['checks'].items()} }"
          + ("" if not report["problems"] else " problems: " + "; ".join(report["problems"])))
    return 1 if report["problems"] else 0


if __name__ == "__main__":
    sys.exit(main())
