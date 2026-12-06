% Hand-written (R/single_cell.R is hand-written; not produced by tools/ops/gen_adapters.py).
\name{sce_variable_genes}
\alias{sce_variable_genes}
\title{Mark the highly variable genes of a SingleCellExperiment}
\description{Fits \code{highly_variable_genes()} (Scanpy's \code{pp.highly_variable_genes}) on an assay and stores
in \code{rowData(x)} one logical column marking the selected genes and the statistics of the flavor under Scanpy's
names: \code{means}, \code{dispersions} and \code{dispersions_norm} for \code{"seurat"} and \code{"cell_ranger"};
\code{means}, \code{variances}, \code{variances_norm} and \code{highly_variable_rank} for \code{"seurat_v3"};
\code{highly_variable_nbatches} (the number of batches that selected each gene) when the genes are scored per
batch or with \code{"seurat_v3"}.}
\usage{
sce_variable_genes(x, assay = "logcounts", name = "highly_variable", batch = NULL, ...)
}
\arguments{
\item{x}{a SingleCellExperiment or a SummarizedExperiment.}
\item{assay}{the assay: log-normalized values for \code{"seurat"} and \code{"cell_ranger"}, raw counts
(\code{"counts"}) for \code{"seurat_v3"}.}
\item{name}{the logical \code{rowData} column marking the selected genes.}
\item{batch}{a \code{colData} column naming each cell's batch: the batches are scored separately and combined, as
Scanpy's \code{batch_key}; NULL: one batch.}
\item{...}{arguments of \code{highly_variable_genes()}, by name (\code{flavor}, \code{n_top_genes}, ...).}
}
\value{\code{x} with the new \code{rowData} columns.}
\seealso{\link{mojolearn-single-cell} for a worked example.}
\examples{
if (requireNamespace("SingleCellExperiment", quietly = TRUE)) {
  counts <- matrix(rpois(2000, 5), nrow = 20,
                   dimnames = list(paste0("gene", 1:20), paste0("cell", 1:100)))
  sce <- sce_normalize(SingleCellExperiment::SingleCellExperiment(assays = list(counts = counts)))
  sce <- sce_variable_genes(sce, n_top_genes = 5L)
  SummarizedExperiment::rowData(sce)
}
}
