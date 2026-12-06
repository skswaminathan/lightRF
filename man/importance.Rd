\name{importance}
\alias{importance}
\alias{importance.lightRF}
\title{Predictor Importance in a Fitted Forest}
\description{Extract the impurity or permutation importance of each predictor
from a fitted forest. Choose the measure when fitting with
\code{\link{lightRF}}.}
\usage{
importance(x, ...)

\method{importance}{lightRF}(x, ...)
}
\arguments{
  \item{x}{A \code{lightRF} object fitted with \code{importance = "impurity"}
  or \code{importance = "permutation"}.}
  \item{...}{Reserved for other methods. The \code{lightRF} method does not
  accept additional arguments.}
}
\details{
For impurity importance, each tree sums the CART split gains at the nodes
where it splits on a given predictor. The forest reports the mean of these
sums over all trees. For regression, the gain is the reduction in residual
sum of squares. For binary classification, it is the reduction in Gini
impurity weighted by the number of observations in the node. The scores
retain these units. A predictor with many candidate split indices has more
opportunities to produce a large gain.

For permutation importance, consider the observations omitted from a tree's
training sample. Compute the tree's error on these out-of-bag observations
before and after a single permutation of the predictor values. The score
is the mean increase in error across trees that have out-of-bag observations,
using mean squared error for regression and misclassification rate for
classification. A tree that never splits on the predictor contributes zero.
A negative score indicates that error decreased after permutation.
Correlated predictors may share or mask each other's contribution.

Permutation importance can be requested with \code{oob.error = FALSE}.
Permutations use a separate random stream initialized from the fitting
\code{seed} (or 1 if \code{seed = NULL}). For a given fitting seed, both
the fitted trees and the state of R's random number generator are the
same across importance settings. When several loaded packages export
\code{importance}, use \code{lightRF::importance(fit)}.
}
\value{A named numeric vector in training predictor order. Permutation
scores are \code{NA} if every tree sampled all observations. Calling
\code{importance()} on a forest fitted with \code{importance = "none"}
raises an error.}
\seealso{\code{\link{lightRF}}, \code{\link{split_counts}}}
\examples{
x <- cbind(a = seq_len(40), b = rep(1:4, 10))
fit <- lightRF(x, factor(x[, 1] > 20),
              num.trees = 5, max_depth = 3, mtry = 2,
              importance = "permutation", num.threads = 1, seed = 2)
importance(fit)
}
