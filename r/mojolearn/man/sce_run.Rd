% Hand-written (R/single_cell.R is hand-written; not produced by tools/ops/gen_adapters.py).
\name{sce_run}
\alias{sce_run}
\alias{sce_pp}
\alias{sce_tl}
\alias{sce_gr}
\title{Run a Scanpy or Squidpy function on a SingleCellExperiment}
\description{Runs the function Scanpy or Squidpy names \code{fn} (\code{"pp.pca"}, \code{"pp.neighbors"},
\code{"tl.umap"}, \code{"tl.leiden"}, \code{"gr.spatial_neighbors"}, ...) on \code{x}, with Scanpy's argument names
and defaults, and returns \code{x} with the results where Bioconductor reads them: the \code{logcounts} assay (or the
assay named by \code{layer}), \code{reducedDims} (\code{"PCA"}, \code{"UMAP"}, \code{"TSNE"}), \code{colData},
\code{rowData}, \code{colPairs} and \code{metadata}. \code{sce_pp$name(x, ...)}, \code{sce_tl$name(x, ...)} and
\code{sce_gr$name(x, ...)} are \code{sce_run(x, "pp.name", ...)} and its siblings. The calls are planned by the same
core plan as the Python AnnData front-end.}
\usage{
sce_run(x, fn, ...)
sce_pp
sce_tl
sce_gr
}
\arguments{
\item{x}{a SingleCellExperiment.}
\item{fn}{the function's Scanpy or Squidpy name, \code{"<namespace>.<name>"}.}
\item{...}{its arguments, by Scanpy's names.}
}
\value{\code{x} with the function's results stored.}
\examples{
if (mojolearn_available() && requireNamespace("SingleCellExperiment", quietly = TRUE) &&
    requireNamespace("jsonlite", quietly = TRUE)) {
  counts <- matrix(rpois(2000, 5), nrow = 20,
                   dimnames = list(paste0("gene", 1:20), paste0("cell", 1:100)))
  assays <- list(logcounts = log1p(counts))
  sce <- SingleCellExperiment::SingleCellExperiment(assays = assays)
  sce <- sce_pp$pca(sce, n_comps = 5L)
  SingleCellExperiment::reducedDimNames(sce)
}
}
