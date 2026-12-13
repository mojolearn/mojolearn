% Hand-written (R/single_cell.R is hand-written; not produced by tools/ops/gen_adapters.py).
\name{sce_reduce}
\alias{sce_reduce}
\title{Store a dimensionality reduction of a SingleCellExperiment}
\description{Fits a dimensionality reduction on an assay (genes x cells, transposed to one row per cell) or on an
existing reduced dimension of \code{x}, and stores the cells' coordinates as a reduced dimension with one row per
cell, named by the cells. The loadings are stored as scater stores them: for PCA the attributes \code{"rotation"}
(one row per gene, one column per component), \code{"varExplained"} and \code{"percentVar"} (percent of the total
variance); for NMF the attribute \code{"basis"} (one row per gene, one column per factor); for truncated SVD the
attribute \code{"rotation"}. UMAP and t-SNE store the embedding of the fit. A model that is already fitted maps
the cells with \code{predict()}.}
\usage{
sce_reduce(x, model = pca(n_components = 50L), assay = "logcounts", dimred = NULL, name = NULL,
           subset_row = NULL)
}
\arguments{
\item{x}{a SingleCellExperiment.}
\item{model}{\code{pca()}, \code{truncated_svd()}, \code{nmf()}, \code{umap()}, \code{tsne()} or another
transformer, unfitted or fitted.}
\item{assay}{the assay to reduce.}
\item{dimred}{instead of \code{assay}, a reduced dimension to reduce further (for example UMAP of the PCA).}
\item{name}{the reduced dimension's name; NULL: \code{"PCA"}, \code{"SVD"}, \code{"NMF"}, \code{"UMAP"} or
\code{"TSNE"} (columns \code{PC1}, \code{SVD1}, \code{NMF1}, \code{UMAP1}, \code{TSNE1}, ...).}
\item{subset_row}{the genes to use (logical, positions or names), for example the highly variable genes.}
}
\value{\code{x} with the reduced dimension \code{name}.}
\seealso{\link{mojolearn-single-cell} for a worked example.}
\examples{
if (requireNamespace("SingleCellExperiment", quietly = TRUE)) {
  counts <- matrix(rpois(2000, 5), nrow = 20,
                   dimnames = list(paste0("gene", 1:20), paste0("cell", 1:100)))
  sce <- sce_normalize(SingleCellExperiment::SingleCellExperiment(assays = list(counts = counts)))
  sce <- sce_reduce(sce, pca(n_components = 5L))
  attr(SingleCellExperiment::reducedDim(sce, "PCA"), "percentVar")
}
}
