\name{lightRF}
\alias{lightRF}
\title{Fit a Random Forest with Gradient-Based CART Split Search}
\description{
Fit a regression or binary classification forest. At each node, the trees
use gradient descent to search for a CART split among the ordered values
of each candidate predictor. A numeric response gives a regression forest.
A factor response with one or two observed classes gives a classification
forest.
}
\usage{
lightRF(x, y, num.trees = 100L, sample_size = NULL,
  replace = TRUE, max_depth = NULL, min_leaf = NULL,
  min_improvement = 1e-6, mtry = NULL, gd_args = list(),
  seed = NULL, store_inbag_indices = TRUE,
  store_inbag_counts = FALSE,
  num.threads = NULL, oob.error = TRUE,
  importance = c("none", "impurity", "permutation"))
}
\arguments{
  \item{x}{A dense numeric or logical matrix, a data frame with numeric or
  logical columns, or a vector of such values for a single predictor.
  Each row represents an observation. All entries must be finite.}
  \item{y}{A response vector with one value per observation. For regression,
  supply finite numeric values. For classification, supply a factor with
  at most two observed classes and no missing values. Use \code{factor(y)}
  if the numbers 0 and 1 denote class labels. Factors with at most two
  declared levels retain their levels and ordering, even if one class is
  absent from the training sample. For factors with more declared levels,
  the fit drops unused levels first.}
  \item{num.trees}{Number of trees to grow (a positive integer).}
  \item{sample_size}{Number of observations drawn for each tree, counting
  repeated draws. The default is the number of training observations.}
  \item{replace}{Logical. If \code{TRUE}, sample with replacement.
  When sampling without replacement, \code{sample_size} must be at most
  the number of training observations.}
  \item{max_depth}{Maximum tree depth, with the root at depth zero.
  \code{NULL} or \code{Inf} allows unrestricted depth.}
  \item{min_leaf}{Minimum number of observations in each child node.
  The default is 5 for regression and 1 for classification.}
  \item{min_improvement}{Minimum absolute reduction in residual sum of
  squares (RSS) required to accept a split. For classification, the fit
  computes RSS on the 0/1 encoding of the response. The threshold must
  be finite and non-negative.}
  \item{mtry}{Number of predictors drawn at random for consideration at
  each node. For \code{p} predictors the defaults are
  \code{max(1, floor(p / 3))} for regression and
  \code{max(1, floor(sqrt(p)))} for classification.
  Values above \code{p} use all predictors.}
  \item{gd_args}{Named list of controls for the split search. See Details.}
  \item{seed}{Optional random seed for fitting and permutation importance.}
  \item{store_inbag_indices}{Logical. Store the indices of the observations
  sampled for each tree in \code{inbag}.}
  \item{store_inbag_counts}{Logical. Store the number of times each observation
  was sampled for each tree in \code{inbag_counts}. The counts use a compact
  representation based on the sampled indices.}
  \item{num.threads}{Number of threads. Use 0 for all detected logical cores.
  With \code{NULL}, the fit uses the first available setting among
  \env{R_LIGHTRF_NUM_THREADS}, \code{getOption("lightRF.num.threads")},
  and \code{getOption("Ncpus")}, with a default of 2.}
  \item{oob.error}{Logical. If \code{TRUE} (the default), compute and
  store out-of-bag predictions and error estimates during fitting.}
  \item{importance}{Measure of predictor importance. Choose \code{"impurity"}
  for CART split gains, \code{"permutation"} for the change in out-of-bag
  error, or \code{"none"} (the default).}
}
\details{
For a given node and candidate predictor, order the observations by the
predictor value. A split index is admissible if it separates distinct values
and leaves at least \code{min_leaf} observations in each child. Starting from
a randomly chosen rank, the search estimates the gradient of the population
RSS objective on the split-index scale and moves among admissible indices.
The tree compares the empirical reductions in RSS at the visited indices
across the candidate predictors. For a binary
response encoded as 0 and 1, ranking splits by their reduction in RSS gives
the same ordering as ranking them by their reduction in Gini impurity.

The following entries in \code{gd_args} control the search.
\describe{
  \item{\code{h_base}}{Base half-width of the local averaging window,
  measured in observation ranks. Supply a positive integer (default 25).
  For a node of size \code{n}, the effective half-width is
  \code{h_n = max(1, min(floor((n - 1) / 4), max(h_base, floor(sqrt(n) / 2))))}.
  At split index \code{k}, the search averages responses from rank
  \code{max(1, k - h_n)} through \code{min(n, k + h_n)}.}
  \item{\code{eta}}{Positive, finite initial step-size parameter. For a
  node with \code{n} observations, the default is
  \code{max(1, sqrt(n), n / 100)}.}
  \item{\code{tol}}{Non-negative tolerance for the magnitude of the
  gradient and for comparing losses at visited split indices.
  The default is \code{1e-8}.}
  \item{\code{max_iter}}{Maximum number of iterations per starting index.
  The default is 40.}
  \item{\code{max_step}}{Optional positive integer bound on the size of an
  update on the split-index scale.}
  \item{\code{n_starts}}{Maximum number of random starting indices per
  candidate predictor. The default is 1. The search samples ranks from
  separate strata. A rank inside a group of ties moves to the next
  admissible boundary on its right. Coincident starts count once.}
  \item{\code{n_hybrid}}{Node-size cutoff for exhaustive CART split search
  (a non-negative integer). At nodes with at most this many sampled
  observations, the search evaluates all admissible split indices for each
  candidate predictor. Larger nodes use gradient search. Node size counts
  repeated draws of the same observation. The default of 0 uses gradient
  search at all node sizes.}
  \item{\code{presort}}{If \code{TRUE} (the default), sort each predictor
  once for the forest. Each node uses the orderings of its sampled predictors.
  Child nodes occupy contiguous ranges in the tree's bootstrap sample.
  Setting \code{FALSE} sorts
  within each node and reduces the memory needed for shared and per-thread
  storage.}
}
The fit uses the training response to determine the response scale. Use the
top-level \code{seed} argument to set the random seed. The \code{gd_args}
list accepts only the controls listed above. Supplying \code{seed},
\code{verbose}, or \code{store_history} in that list raises an error.

A classification forest trained on a single observed class predicts that
class for every new observation. This also applies when a training fold
contains only one of two declared levels.

For out-of-bag (OOB) prediction, each observation receives predictions only
from trees whose training samples omitted it. Permutation importance uses
these samples even when \code{oob.error = FALSE}. Both diagnostics can be
computed during fitting with both in-bag storage options set to \code{FALSE}.
}
\value{
An object of class \code{"lightRF"} containing the call, fitted trees,
training predictors and response, fitting controls, and any requested
in-bag data. The fitted object records the node-size cutoff in \code{n_hybrid}.
Use \code{predict(object, newdata)} for new observations or
\code{predict(object)} for OOB predictions.

With \code{oob.error = TRUE}, \code{oob_predictions} contains the OOB
prediction for each training observation, and \code{oob_counts} gives the
number of trees contributing to it. An observation with zero contributing
trees receives \code{NA} and is omitted from error estimates.
\describe{
  \item{Regression}{\code{oob_error} and \code{oob_mse} give the mean
  squared error. \code{oob_rmse} is its square root, and
  \code{oob_r_squared} is \eqn{1 - SSE/SST} over observations with OOB
  predictions. The latter is \code{NA} for a constant response on these
  observations.}
  \item{Classification}{\code{oob_error} gives the misclassification rate.
  \code{oob_predictions} is a factor, and \code{oob_votes} gives the
  fraction of votes for each class. Both use the level order in
  \code{classes}. The rows of \code{oob_confusion} index observed classes
  and the columns index predicted classes. The object retains the factor
  response in \code{y} and its numeric encoding in \code{y_encoded}.}
}
Scalar OOB error estimates are \code{NA} when no observation has an OOB
prediction. OOB fields omitted during fitting return \code{NULL} when
accessed with \code{$}. See \link{lightRF-oob} for details.

When requested, \code{variable_importance} contains a named numeric vector
of scores. See \code{\link{importance}} for their definition.
Use \code{saveRDS()} and \code{readRDS()} to save and restore a fitted forest.
}
\seealso{\code{\link{predict.lightRF}},
\code{\link{importance}},
\link{lightRF-oob}}
\examples{
set.seed(11)
x <- cbind(signal = runif(60), noise = runif(60))
y <- 2 * x[, "signal"] + rnorm(60, sd = 0.1)
fit <- lightRF(x, y, num.trees = 10, max_depth = 4,
              num.threads = 1, seed = 7, importance = "impurity")
fit
predict(fit, x[1:3, , drop = FALSE])
fit$oob_error
importance(fit)

single_fit <- lightRF(x[, "signal"], y, num.trees = 10,
                    max_depth = 4, num.threads = 1, seed = 7)
predict(single_fit, c(0.2, 0.8))

binary_y <- factor(ifelse(x[, "signal"] > 0.5, "high", "low"))
binary_fit <- lightRF(x, binary_y, num.trees = 10,
                     max_depth = 4, num.threads = 1, seed = 7)
predict(binary_fit, x[1:3, , drop = FALSE], type = "prob")
}
