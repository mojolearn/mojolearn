# Files of scipy.io (`formats/io_*.mojo`)

Readers and writers from the formats' public descriptions, bytes in and arrays out, on the host on every column. Schema:
`src/core/schema/functions/io.json`, `io_wavfile.json`, `io_arff.json`; table `mojolearn.io.functions.v1`; unit `fileio`.

| File | What it holds |
|---|---|
| `io_words.mojo` | what the formats share: a file's bytes, the answer's fields, lines and numbers of a text, row-major and column-major |
| `io_market.mojo` | Matrix Market: `mmread`, `mminfo`, `mmwrite` |
| `io_wave.mojo` | WAV: `wavfile.read`, `wavfile.write` |
| `io_arff.mojo` | ARFF: `arff.loadarff` |
| `io_harwell.mojo` | Harwell-Boeing: `hb_read`, `hb_write` |
| `io_mat_words.mojo`, `io_mat_read.mojo`, `io_mat_write.mojo` | MATLAB level 5: `loadmat`, `whosmat`, `savemat` |
| `io_netcdf.mojo` | netCDF classic: `netcdf_file`, `netcdf_write`, over `netcdf_read.mojo`, the parser MINC images use |
| `io_entry.mojo` | the thirteen operations |

A reader takes a path or, as `content`, the file's bytes; a writer with no path answers the bytes. SciPy's open file objects belong to
the calling language.

## Containers

A cell array is a list of its rows, a struct a mapping, a sparse matrix its CSR parts: the nested form every answer of the library
has (`core/result_array.mojo`). `savemat` takes the same form back by names with dots, so a file can be read and written again. A row of
cells comes back as row 0 of a cell array: MATLAB has no other.

## What is not read, and why

| Name | Why |
|---|---|
| `readsav` (IDL .sav) | the format is unpublished; SciPy follows a reverse-engineered description |
| `FortranFile` | the marks around a record and its types are the compiler's, not the file's: there is no contract to hold |
| `.mat` 7.3 | HDF5 with MATLAB's own layout of references; `formats/hdf5_read.mojo` serves `.h5ad` files. Save with `-v7` |
| `.mat` 4 | refused in words; save with `-v7` |
| complex sparse matrices | sparse matrices hold real numbers here |

The reference is SciPy 1.18, read for behaviour. Served beyond it: symmetric, skew and pattern Harwell-Boeing files, ARFF string columns.
