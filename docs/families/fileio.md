# Files of scipy.io (`formats/io_*.mojo`)

Readers and writers from the formats' public descriptions, bytes in and arrays out, on the host on every column. Schema:
`src/core/schema/functions/io.json`, `io_wavfile.json`, `io_arff.json`; table `mojolearn.io.functions.v1`; unit `fileio`.

| File | What it holds |
|---|---|
| `io_words.mojo` | what the formats share: a file's bytes, the answer's fields, lines and numbers of a text, row-major and column-major |
| `io_market.mojo` | Matrix Market: `mmread`, `mminfo`, `mmwrite` |
| `io_wave.mojo` | WAV: `wavfile.read`, `wavfile.write` |
| `io_arff.mojo` | ARFF: `arff.loadarff`, `arff.savearff` |
| `io_harwell.mojo` | Harwell-Boeing: `hb_read`, `hb_write` |
| `io_mat_words.mojo`, `io_mat_read.mojo`, `io_mat_write.mojo` | MATLAB level 5: `loadmat`, `whosmat`, `savemat` |
| `io_mat_four.mojo` | MATLAB version 4, read and written |
| `io_mat_hdf.mojo` | MATLAB version 7.3, read through the library's HDF5 reader (`hdf5_file.mojo`, `hdf5_read.mojo`, `hdf5_data.mojo`) |
| `io_netcdf.mojo` | netCDF classic: `netcdf_file`, `netcdf_write`, over `netcdf_read.mojo`, the parser MINC images use |
| `io_sav.mojo` | IDL's .sav: `readsav`, packed files too |
| `io_fortran.mojo` | Fortran's unformatted sequential files: `FortranFile`, `fortran_write` |
| `io_entry.mojo` | the first fourteen operations |
| `io_records_entry.mojo` | the three of .sav and Fortran files, `matfile_version` and `varmats_from_mat`, table `mojolearn.io.records.v1`, schema `io_records.json` |

A reader takes a path or, as `content`, the file's bytes; a writer with no path answers the bytes, and with one answers nothing (None),
as SciPy's do. SciPy's open file objects belong to
the calling language.

## Containers

A cell array is a list of its rows, a struct a mapping, a sparse matrix its CSR parts: the nested form every answer of the library
has (`core/result_array.mojo`). `savemat` takes the same form back by names with dots, so a file can be read and written again. A row of
cells comes back as row 0 of a cell array: MATLAB has no other.

## What is not read, and why

| Name | Why |
|---|---|
| IDL's system variables and compiled routines in a .sav file | the first are IDL's own settings, the second a program in a form IDL alone runs; `readsav` passes over both, as SciPy does |
| Pointers of a .sav file that go round | a list of lists has no form for them; refused in words |
| Which compiler wrote a Fortran file, what its numbers are, the padding inside a derived type | the file has no word of it: the caller's `header_dtype` and `dtypes` say the first two, and a padded type is read as bytes |
| Fortran's direct-access and stream files | they have no marks: `numpy.fromfile` reads them |
| MATLAB's classdef objects, tables and function handles | classes of MATLAB's own, whose layout is not published; an object of an older class is read |
| `mat_struct` (`struct_as_record=False`), `netcdf_variable`, ARFF's `MetaData` | Python objects whose attributes hold what is here a mapping, the one form every language has |
| `FortranEOFError` | SciPy raises it when a record is asked for behind the last one; `FortranFile` answers every record at once |
| `MatReadWarning`, `MatWriteWarning`, `WavFileWarning` | `savemat` warns of a name it leaves out as a `UserWarning`, the readers have nothing to warn of |
| `mmwrite` of a complex sparse matrix | no call takes a sparse matrix of complex numbers yet; a dense one is written, and `savemat` writes the parts of a sparse one |
| ARFF sparse rows, dates with a time zone | SciPy reads neither |
| `load_iris`, `load_wine`, `load_breast_cancer`, `load_diabetes`, `load_digits`, `load_linnerud` | none of these tables is in this repository. scikit-learn installs them with itself (`sklearn.datasets.load_iris()`), and the UCI Machine Learning Repository holds iris, wine, the breast cancer and the digits tables; hand the arrays to any function here |

The reference is SciPy 1.18, read for behaviour. Served beyond it: symmetric, skew and pattern Harwell-Boeing files, ARFF string
columns and writing ARFF, and `.mat` files of version 7.3.
