\name{predict.lightRF}
\alias{predict.lightRF}
\title{Predict from a Fitted Random Forest}
\description{
Predict responses for new observations using a forest fitted by
\code{\link{lightRF}}. Omit \code{newdata} to obtain out-of-bag (OOB)
predictions for the training observations.
}
\usage{
\method{predict}{lightRF}(object, newdata = NULL,
  predict.all = FALSE, type = c("response", "prob", "class"),
  num.threads = NULL, ...)
}
\arguments{
  \item{object}{A fitted \code{lightRF} object.}
  \item{newdata}{A dense matrix or data frame of finite numeric or logical
  predictor values, or a vector for a model with a single predictor.
  Column names, when supplied, must include all training predictor names.
  Named columns are matched by name. An unnamed matrix must contain the
  training predictors in their original order. Use \code{NULL} (the default)
  for OOB predictions.}
  \item{predict.all}{Logical. If \code{TRUE}, return a prediction from each
  tree for every observation in \code{newdata}. The default of \code{FALSE}
  returns the forest prediction.}
  \item{type}{Use \code{"response"} for numeric regression predictions or
  predicted class labels. For classification, \code{"class"} also returns
  class labels, and \code{"prob"} returns the fraction of trees voting for
  each class.}
  \item{num.threads}{Number of threads. Use 0 for all detected logical cores.
  With \code{NULL}, prediction uses the first available setting among
  \env{R_LIGHTRF_NUM_THREADS}, \code{getOption("lightRF.num.threads")},
  and \code{getOption("Ncpus")}, with a default of 2.}
  \item{...}{Reserved for the \code{predict} generic. This method takes
  no additional arguments.}
}
\details{
A regression forest averages the predictions of its trees. In classification,
each tree casts one vote for a class. The forest predicts the class with the
most votes and resolves a tie in favor of the second response level.
A forest trained on one observed class predicts that class with a vote share
of 1. Any retained absent class receives a vote share of 0.

With \code{predict.all = TRUE}, prediction requires explicit \code{newdata}
and returns each tree's numeric response or class label for all supported
values of \code{type}. The resulting matrix has one entry per observation
per tree and can require substantially more memory than the forest prediction.

With \code{newdata = NULL}, the method returns the stored OOB predictions
when available. Otherwise it computes them from the training data and
retained in-bag indices or counts. The computation returns predictions
directly, leaving the stored error summaries as fitted. To use all trees
to predict the training observations, supply the training predictors as
\code{newdata}.
}
\value{
By default, a numeric vector for regression or a factor for classification.
For classification with \code{type = "prob"}, the result is a numeric matrix
with one column per class. Factor levels and matrix columns follow the order
in \code{object$classes}. OOB predictions follow training observation order,
with \code{NA} for observations sampled by every tree.

With \code{predict.all = TRUE}, the result is a matrix with observations in
rows and trees in columns. Entries are numeric for regression and character
class labels for classification.
}
\seealso{\code{\link{lightRF}}, \link{lightRF-oob}}
\examples{
x <- cbind(a = seq_len(30), b = rep(1:3, 10))
fit <- lightRF(x, sin(x[, 1]), num.trees = 5, max_depth = 3,
              num.threads = 1, seed = 1)
predict(fit, x[1:2, , drop = FALSE])
predict(fit, x[1:2, , drop = FALSE], predict.all = TRUE)
head(predict(fit))
}
