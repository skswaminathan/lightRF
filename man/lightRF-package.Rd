\name{lightRF-package}
\alias{lightRF-package}
\docType{package}
\title{Accelerating CART Split Search in Random Forests}
\description{
\pkg{lightRF} fits random forests for regression and binary classification.
For each candidate predictor at a node, the trees use gradient descent to
search over ordered split indices. Smaller nodes can use exhaustive CART
split search. Forest fitting and prediction run in C++ and can use multiple
threads.
}
\details{
Use \code{\link{lightRF}} to fit a forest with a numeric response for
regression or a factor response for classification. Use \code{predict(fit,
newdata)} for new observations and \code{predict(fit)} for out-of-bag
predictions. The package provides out-of-bag error estimates and two
measures of predictor importance, based on impurity reduction or
permutation. For worked examples, see
\code{vignette("getting-started", package = "lightRF")}.
}
\section{License}{
Copyright (C) 2026 Shreyas Swaminathan.

This package is free software, licensed under the GNU General Public License,
version 3 only (GPL-3.0-only). You may redistribute and modify it under the
terms of that license. The license covers the package's code, documentation,
examples, and tests; dependencies retain their own licenses.

The package is distributed without any warranty, including the implied
warranties of merchantability or fitness for a particular purpose.
See the complete license for details. It is included in \file{LICENSE.md} in
the source repository, available at
\url{https://www.r-project.org/Licenses/GPL-3}, and supplied with R.
Use \code{RShowDoc("GPL-3")} to read the installed R copy.
}
\author{Shreyas Swaminathan \email{sks282@cornell.edu}}
\seealso{\code{\link{lightRF}},
\code{\link{predict.lightRF}},
\link{lightRF-oob}}
