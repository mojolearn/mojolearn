% Hand-written (R/single_cell.R is hand-written; not produced by tools/ops/gen_adapters.py).
\name{sce_as_single_cell_data}
\alias{sce_as_single_cell_data}
\alias{sce_from_single_cell_data}
\title{A SingleCellExperiment as a Mojolearn SingleCellData, and back}
\description{\code{sce_as_single_cell_data(x)} puts a SingleCellExperiment onto Mojolearn's AnnData-compatible
container, with cells as rows and AnnData's slot names: the assays as layers (the \code{logcounts} assay also as
\code{X}), \code{reducedDims} as obsm, \code{colPairs} as obsp, \code{colData} as obs, \code{rowData} as var and
\code{metadata} as uns. \code{sce_from_single_cell_data(scd)} makes a SingleCellExperiment from a container, for
example one \code{adapters_h5ad$read_h5ad(path)} read from an .h5ad file.}
\usage{
sce_as_single_cell_data(x)
sce_from_single_cell_data(scd)
}
\arguments{
\item{x}{a SingleCellExperiment.}
\item{scd}{a SingleCellData.}
}
\value{A SingleCellData (\code{sce_as_single_cell_data}) or a SingleCellExperiment (\code{sce_from_single_cell_data}).}
