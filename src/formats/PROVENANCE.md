# Provenance of the file readers

What the readers named below follow. The code, the refusals and the split of the work over the cores are Mojolearn's own. No
source code was copied, and no Modular source was read (`docs/MODULAR_LICENSE_REVIEW.md`; `AGENTS.md`, "Modular MAX licensing").

| What | Source |
| --- | --- |
| `bz2_read.mojo`: the bzip2 stream | The format: M. Burrows and D. J. Wheeler, "A Block-sorting Lossless Data Compression Algorithm", SRC Research Report 124 (1994), with the block's layout as public descriptions of the format give it. The words of its refusals and the rule for bytes after a stream are the behaviour of Python's `bz2` module (PSF License), known from its documentation. No bzip2 source was read |
| `bz2_read.mojo`: the randomised block | The format's table of 512 numbers and the rule by which it is read: facts of the format, taken from Apache Commons Compress (`Rand.java`, `BZip2CompressorInputStream.java`; Apache License 2.0), read for the numbers and the behaviour only |
| `zstd_read.mojo` | IETF RFC 8878, "Zstandard Compression and the 'application/zstd' Media Type" (2021), its default distributions and code tables included, and the format document its authors publish beside it. XXH64 from its published specification (Y. Collet). No zstd or xxHash source was read. The refusals' words follow Python's `compression.zstd` |
| `compress_read.mojo` | T. A. Welch, "A Technique for High-Performance Data Compression", IEEE Computer 17(6), 1984, and the `.Z` file's layout as public descriptions give it. No compress or gzip source was read |
| `lzf.mojo` | The LZF code as public descriptions give it; the HDF5 filter's number, name and three values as the HDF Group's filter registry and h5py (BSD-3-Clause) state them. No LibLZF source was read |
| `netcdf_read.mojo`: the 64-bit data format | The "NetCDF 64-bit Data Format Specification" (CDF-5) of the PnetCDF and NetCDF projects |
| `hdf5_read.mojo`: soft and external links, object references | The HDF Group, "HDF5 File Format Specification" 3.0 |
| `hdf5_data.mojo`: the extensible array and version 2 B-tree chunk indexes | The same specification ("Extensible Array Index", "Version 2 B-trees", record types 10 and 11), and the sizes of an extensible array's blocks and the order of its entries as the HDF Group's library (BSD-style licence) defines them, behaviour only, no code copied |
| `hdf5_data.mojo`: the fletcher32 filter | J. G. Fletcher, "An Arithmetic Checksum for Serial Transmissions", IEEE Transactions on Communications 30(1), 1982, with the word order and the four bytes behind the chunk of HDF5's filter 3, behaviour only |
| `formats_analyze.mojo`: MATLAB v7.3 files | The HDF5 layout of MATLAB's MAT-files 7.3 as MathWorks and public readers describe it |
| `formats_dicom.mojo`: pixels of 1 and 64 bits, Float and Double Float Pixel Data | DICOM PS3.3 and PS3.5; which forms are read, and the words of the refusals, are pydicom's (MIT), its documentation and `pixels/common.py`, behaviour only |
| `h5ad_read.mojo`: AnnData 0.7's categorical columns | anndata 0.13.4 `_io/specs/methods.py` `read_series` (BSD-3-Clause), behaviour only |
| `netcdf_read.mojo`: record variables | Unidata, "NetCDF Classic Format Specification" (the NetCDF Users Guide, "File Format Specifications"): the record size, the padding of a record variable's slab and the one-variable exception |
| `formats_minc.mojo`, `formats_afni.mojo`, `formats_load.mojo`: which names are packed files, which shapes a volume has | The behaviour of nibabel (MIT), read for behaviour only |
| `single_cell_data.mojo`, `h5ad_write.mojo`: a data frame in obsm and varm | The `.h5ad` on-disk format as anndata's documentation describes it (BSD-3-Clause), behaviour only |
