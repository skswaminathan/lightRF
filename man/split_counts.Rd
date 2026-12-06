\name{split_counts}
\alias{split_counts}
\title{Count Forest Splits by Predictor}
\description{Count the internal nodes that split on each predictor across
all trees in a fitted forest.}
\usage{split_counts(forest)}
\arguments{\item{forest}{A \code{lightRF} object, as returned by
\code{\link{lightRF}}.}}
\details{Each split contributes one to the count for its predictor,
regardless of the number of observations in the node or the reduction in
impurity. See \code{\link{importance}} for measures based on impurity
reduction or the change in out-of-bag error after permutation.}
\value{A data frame with the predictor names in \code{feature} and their
counts in \code{split_count}, ordered by decreasing count. Predictors
unused by the forest have count zero.}
\seealso{\code{\link{lightRF}},
\code{\link{importance}}}
