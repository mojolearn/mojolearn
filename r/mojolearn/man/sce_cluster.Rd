% Hand-written (R/single_cell.R is hand-written; not produced by tools/ops/gen_adapters.py).
\name{sce_cluster}
\alias{sce_cluster}
\title{Cluster the cells of a SingleCellExperiment}
\description{Fits a clustering model on a reduced dimension (default \code{"PCA"}) or an assay of \code{x} and
stores one label per cell in \code{colData(x)}, in the column that \code{SingleCellExperiment::colLabels()} reads
by default. The labels are stored by cell: subsetting or reordering the cells keeps each label with its cell. A
model that is already fitted labels the cells with \code{predict()}.}
\usage{
sce_cluster(x, model = k_means(), dimred = "PCA", assay = NULL, name = "label")
}
\arguments{
\item{x}{a SingleCellExperiment, or a SummarizedExperiment when \code{assay} is given.}
\item{model}{a clustering model: \code{k_means()}, \code{dbscan()} or another clustering estimator function, unfitted
or fitted.}
\item{dimred}{the reduced dimension to cluster (one row per cell).}
\item{assay}{instead of \code{dimred}, the assay to cluster (genes x cells; transposed to one row per cell).}
\item{name}{the \code{colData} column the labels are stored in.}
}
\value{\code{x} with \code{colData(x)[[name]]}: a factor of cluster numbers from 1 (\code{dbscan()}'s noise cells
are 0).}
\seealso{\link{mojolearn-single-cell} for a worked example.}
\examples{
if (requireNamespace("SingleCellExperiment", quietly = TRUE)) {
  counts <- matrix(rpois(2000, 5), nrow = 20,
                   dimnames = list(paste0("gene", 1:20), paste0("cell", 1:100)))
  sce <- SingleCellExperiment::SingleCellExperiment(assays = list(counts = counts))
  sce <- sce_reduce(sce_normalize(sce), pca(n_components = 5L))
  sce <- sce_cluster(sce, k_means(n_clusters = 3L))
  table(SingleCellExperiment::colLabels(sce))
}
}
