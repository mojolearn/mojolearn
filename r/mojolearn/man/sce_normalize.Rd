% Hand-written (R/single_cell.R is hand-written; not produced by tools/ops/gen_adapters.py).
\name{sce_normalize}
\alias{sce_normalize}
\title{Normalize the counts of a SingleCellExperiment}
\description{Total-count normalization of an assay of counts (as Scanpy's \code{pp.normalize_total}:
\code{total_count_normalizer()}), then the logarithm of one plus the normalized values (as Scanpy's
\code{pp.log1p}: \code{log1p_transformer()}, the natural logarithm unless \code{log_base} is given). Each result is
stored as a new assay, genes x cells, with the experiment's names. A sparse or disk-backed assay is made dense up
to \code{getOption("mojolearn.densify_limit", 5e7)} values; above that the function stops and says how to proceed.}
\usage{
sce_normalize(x, assay = "counts", name = "normcounts", log_name = "logcounts", target_sum = NULL,
              log_base = NULL, ...)
}
\arguments{
\item{x}{a SingleCellExperiment or a SummarizedExperiment.}
\item{assay}{the assay of counts.}
\item{name}{the assay the normalized counts are stored in; NULL: not stored.}
\item{log_name}{the assay the logarithm is stored in; NULL: not computed.}
\item{target_sum}{each cell's total after normalization; NULL: the median of the cells' positive totals.}
\item{log_base}{the logarithm's base; NULL: the natural logarithm.}
\item{...}{further arguments of \code{total_count_normalizer()}, by name.}
}
\value{\code{x} with the new assays.}
\seealso{\link{mojolearn-single-cell} for a worked example.}
\examples{
if (requireNamespace("SingleCellExperiment", quietly = TRUE)) {
  counts <- matrix(rpois(2000, 5), nrow = 20,
                   dimnames = list(paste0("gene", 1:20), paste0("cell", 1:100)))
  sce <- SingleCellExperiment::SingleCellExperiment(assays = list(counts = counts))
  sce <- sce_normalize(sce, target_sum = 1e4)
  SummarizedExperiment::assayNames(sce)
}
}
