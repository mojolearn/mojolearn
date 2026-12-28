# Provenance of the file readers

What the readers named below follow. The code, the refusals and the split of the work over the cores are Mojolearn's own. No
source code was copied, and no Modular source was read (`docs/MODULAR_LICENSE_REVIEW.md`; `AGENTS.md`, "Modular MAX licensing").

| What | Source |
| --- | --- |
| `bz2_read.mojo`: the bzip2 stream | The format: M. Burrows and D. J. Wheeler, "A Block-sorting Lossless Data Compression Algorithm", SRC Research Report 124 (1994), with the block's layout as public descriptions of the format give it. The words of its refusals and the rule for bytes after a stream are the behaviour of Python's `bz2` module (PSF License), known from its documentation. No bzip2 source was read |
| `netcdf_read.mojo`: record variables | Unidata, "NetCDF Classic Format Specification" (the NetCDF Users Guide, "File Format Specifications"): the record size, the padding of a record variable's slab and the one-variable exception |
| `formats_minc.mojo`, `formats_afni.mojo`, `formats_load.mojo`: which names are packed files, which shapes a volume has | The behaviour of nibabel (MIT), read for behaviour only |
| `single_cell_data.mojo`, `h5ad_write.mojo`: a data frame in obsm and varm | The `.h5ad` on-disk format as anndata's documentation describes it (BSD-3-Clause), behaviour only |
