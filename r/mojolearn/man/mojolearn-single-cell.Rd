% Hand-written (R/single_cell.R is hand-written; not produced by tools/ops/gen_adapters.py).
\name{mojolearn-single-cell}
\alias{mojolearn-single-cell}
\title{Clustering a SingleCellExperiment}
\description{
Mojolearn's estimators take a matrix with one row per sample. A \code{SingleCellExperiment} holds its assays with
one row per gene and one column per cell, and its reduced dimensions with one row per cell. The \code{sce_*}
functions take the matrix out of the experiment the right way round, run a Mojolearn estimator on it, and return
the same experiment with the result stored where Bioconductor tools look for it, named by the cells and genes.
}
\details{
\tabular{lll}{
  \code{\link{sce_normalize}()} \tab \code{total_count_normalizer()}, \code{log1p_transformer()} \tab assays
    \code{"normcounts"}, \code{"logcounts"} \cr
  \code{\link{sce_variable_genes}()} \tab \code{highly_variable_genes()} \tab \code{rowData} columns
    \code{highly_variable}, \code{means}, ... \cr
  \code{\link{sce_reduce}()} \tab \code{pca()}, \code{truncated_svd()}, \code{nmf()}, \code{umap()}, \code{tsne()}
    \tab \code{reducedDim} \code{"PCA"}, \code{"SVD"}, \code{"NMF"}, \code{"UMAP"}, \code{"TSNE"} \cr
  \code{\link{sce_cluster}()} \tab \code{k_means()}, \code{dbscan()} \tab \code{colData} column \code{label} (read
    by \code{colLabels()}) \cr
}

The \code{SingleCellExperiment} package is installed separately, with
\code{BiocManager::install("SingleCellExperiment")}.

\code{sce_normalize()} follows Scanpy: the counts of each cell are scaled to \code{target_sum} and
\code{"logcounts"} is the natural logarithm of one plus the normalized value (\code{log_base = 2} for base 2).

The labels of \code{sce_cluster()} are stored by cell: subsetting or reordering the cells of the experiment keeps
each label with its cell. A fitted model labels new cells with \code{predict()}: pass it instead of an unfitted one.

A sparse (\code{dgCMatrix}) or disk-backed (\code{DelayedArray}) assay is made dense before it is passed on, up to
\code{getOption("mojolearn.densify_limit", 5e7)} values; above that the functions stop and say how to proceed:
select genes first (\code{x[genes, ]}, or \code{subset_row} of \code{sce_reduce()}), or make the assay dense
yourself.
}
\seealso{\code{\link{sce_normalize}}, \code{\link{sce_variable_genes}}, \code{\link{sce_reduce}},
\code{\link{sce_cluster}}}
\examples{
if (requireNamespace("SingleCellExperiment", quietly = TRUE)) {
  # counts of 200 genes in 300 cells from three cell types; each type expresses its own 20 marker genes more
  set.seed(1)
  type <- rep(c("A", "B", "C"), each = 100)
  rate <- matrix(1, nrow = 200, ncol = 300)
  rate[1:20, type == "A"] <- 8
  rate[21:40, type == "B"] <- 8
  rate[41:60, type == "C"] <- 8
  counts <- matrix(rpois(length(rate), rate), nrow = 200,
                   dimnames = list(paste0("gene", 1:200), paste0("cell", 1:300)))
  sce <- SingleCellExperiment::SingleCellExperiment(assays = list(counts = counts))

  # normalize, select genes, reduce
  sce <- sce_normalize(sce, target_sum = 1e4)
  sce <- sce_variable_genes(sce, n_top_genes = 60L)
  hv <- SummarizedExperiment::rowData(sce)$highly_variable
  table(hv)
  sce <- sce_reduce(sce, pca(n_components = 10L, random_state = 0L), subset_row = hv)
  head(attr(SingleCellExperiment::reducedDim(sce, "PCA"), "percentVar"))

  # cluster
  sce <- sce_cluster(sce, k_means(n_clusters = 3L, random_state = 0L))
  table(SingleCellExperiment::colLabels(sce), type)

  # a fitted model labels a subset of the cells, cell by cell
  model <- fit(k_means(n_clusters = 3L, random_state = 0L), SingleCellExperiment::reducedDim(sce, "PCA"))
  some <- sce_cluster(sce[, c(5, 150, 290)], model)
  SingleCellExperiment::colLabels(some)

  # an embedding for plotting
  sce <- sce_reduce(sce, umap(n_neighbors = 15L, min_dist = 0.5, random_state = 0L), dimred = "PCA")
  head(SingleCellExperiment::reducedDim(sce, "UMAP"))
}
}
