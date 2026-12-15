% Hand-written (R/single_cell.R is hand-written; not produced by tools/ops/gen_adapters.py).
\name{mojolearn-single-cell}
\alias{mojolearn-single-cell}
\title{Single-cell analysis of a SingleCellExperiment}
\description{
Scanpy's and Squidpy's functions run on a \code{SingleCellExperiment} with \code{\link{sce_run}()} or its
namespaces \code{sce_pp}, \code{sce_tl} and \code{sce_gr}. Each call takes its inputs from the experiment, runs the
Mojolearn function, and returns the same experiment with the results stored where Bioconductor tools look for them,
named by the cells and genes.
}
\details{
\tabular{ll}{
  \code{sce_pp$normalize_total(x)}, \code{sce_pp$log1p(x)} \tab total-count normalization, then the logarithm of one
    plus the value \cr
  \code{sce_pp$highly_variable_genes(x, n_top_genes = 60L)} \tab \code{rowData} column \code{highly_variable} and
    the flavor's statistics \cr
  \code{sce_pp$pca(x, n_comps = 10L)} \tab \code{reducedDim} \code{"PCA"} \cr
  \code{sce_pp$neighbors(x)} \tab the neighbors graph, in \code{colPairs} \cr
  \code{sce_tl$umap(x)}, \code{sce_tl$tsne(x)} \tab \code{reducedDim} \code{"UMAP"}, \code{"TSNE"} \cr
  \code{sce_tl$leiden(x)}, \code{sce_tl$louvain(x)} \tab \code{colData} cluster column \cr
}

The \code{SingleCellExperiment} package is installed separately, with
\code{BiocManager::install("SingleCellExperiment")}.

Any estimator of the package (\code{k_means()}, \code{dbscan()}, \code{nmf()}, ...) is fitted on a matrix taken from
the experiment, for example \code{fit_predict(k_means(n_clusters = 3L), SingleCellExperiment::reducedDim(x, "PCA"))}.
}
\seealso{\code{\link{sce_run}}}
\examples{
if (mojolearn_available() && requireNamespace("SingleCellExperiment", quietly = TRUE) &&
    requireNamespace("jsonlite", quietly = TRUE)) {
  set.seed(1)
  counts <- matrix(rpois(200 * 300, 2), nrow = 200,
                   dimnames = list(paste0("gene", 1:200), paste0("cell", 1:300)))
  sce <- SingleCellExperiment::SingleCellExperiment(assays = list(counts = counts))
  sce <- sce_pp$normalize_total(sce, target_sum = 1e4)
  sce <- sce_pp$log1p(sce)
  sce <- sce_pp$pca(sce, n_comps = 10L)
  sce <- sce_pp$neighbors(sce)
  sce <- sce_tl$leiden(sce)
  SingleCellExperiment::reducedDimNames(sce)
}
}
