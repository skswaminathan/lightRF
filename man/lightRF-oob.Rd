\name{lightRF-oob}
\alias{lightRF-oob}
\title{Out-of-Bag Predictions and Error}
\description{
For each training observation, an out-of-bag (OOB) prediction uses the
trees whose training samples omitted that observation. Use
\code{predict(object)} to obtain these predictions. By default,
\code{\link{lightRF}} also computes OOB error during fitting.
}
\details{
In regression, the OOB prediction is the mean of the contributing tree
predictions. In classification, each contributing tree casts one vote.
The predicted class is the one with the most votes, with ties resolved
in favor of the second response level. Use
\code{predict(object, type = "prob")} for the fraction of votes for each
class, in response-level order. A forest fitted to a single observed class
assigns that class a vote share of 1 wherever an OOB prediction is
available. Any retained absent class has a vote share of 0.

With \code{oob.error = TRUE}, the fitted object stores the following
quantities.
\describe{
  \item{\code{oob_counts}, \code{oob_predictions}}{For each training
  observation, the number of contributing trees and the OOB prediction.
  The prediction is numeric for regression and a factor for classification.}
  \item{\code{oob_error}}{The mean squared error for regression or the
  misclassification rate for classification, computed over observations
  with at least one OOB prediction.}
  \item{\code{oob_mse}, \code{oob_rmse}, \code{oob_r_squared}}{For
  regression, the mean squared error, its square root, and
  \eqn{1 - SSE/SST} over the same observations. When their response is
  constant, \code{oob_r_squared} is \code{NA}.}
  \item{\code{oob_votes}, \code{oob_confusion}}{For classification,
  a matrix of OOB vote shares with one column per retained response level,
  and a confusion table with observed classes in rows and predicted classes
  in columns.}
}
An observation sampled by every tree has an OOB count of zero and an OOB
prediction of \code{NA}. When each tree samples all observations without
replacement, every observation has count zero and the scalar error estimates
are \code{NA}.

If \code{oob.error = FALSE}, \code{predict(object)} can compute OOB
predictions from the training data and the in-bag indices or counts. Retain
at least one of these when fitting to use this option. The call returns
the predictions directly. To obtain predictions from individual trees,
supply \code{newdata} explicitly and set \code{predict.all = TRUE}.
}
\seealso{\code{\link{lightRF}}, \code{\link{predict.lightRF}}}
\examples{
x <- cbind(a = seq_len(40), b = rep(1:4, 10))
fit <- lightRF(x, sqrt(x[, 1]), num.trees = 10, max_depth = 3, oob.error = TRUE,
              num.threads = 1, seed = 3)
head(predict(fit))
fit$oob_error
}
