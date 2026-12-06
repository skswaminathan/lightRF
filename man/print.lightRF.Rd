\name{print.lightRF}
\alias{print.lightRF}
\title{Print a Summary of a Fitted Random Forest}
\description{Display the type of forest, the number of trees, and the
selected measure of predictor importance. If out-of-bag error was computed,
the summary also reports the error and the number of training observations
with at least one out-of-bag prediction.}
\usage{
\method{print}{lightRF}(x, ...)
}
\arguments{
  \item{x}{A fitted \code{lightRF} object.}
  \item{...}{Reserved for the \code{print} generic.}
}
\value{The object, invisibly.}
\seealso{\code{\link{lightRF}}}
