# Accelerating CART Split Search in Random Forests

`lightRF` fits random forests for regression and binary classification. At each
node, exhaustive CART split search evaluates every admissible threshold for each
candidate predictor. This search can be expensive when a node contains many
observations and a continuous predictor takes many distinct values.

For a given predictor, the split index is the number of observations with
predictor values at or below a candidate threshold. `lightRF` estimates the
gradient of the population residual sum of squares (RSS) on this index scale.
The gradient determines which split indices to visit. Among the splits
examined, the algorithm selects the one with the largest reduction in empirical
RSS. For binary responses encoded as 0 and 1, ranking splits by RSS reduction
gives the same ordering as ranking them by Gini impurity reduction.

## Installation

Installation requires R 4.1.0 or later and a C++17 compiler. Run the following
in R:

```r
install.packages("devtools")  # Run once
devtools::install_github("skswaminathan/lightRF")
```

`devtools` installs the required R dependencies and compiles the package.

<details>
<summary>Compiler optimization (recommended)</summary>

For GCC or Clang, we recommend compiling with `-O2` for fitting performance.
`devtools` uses R's compiler settings. If the last optimization flag in the C++
compilation output is already `-O2`, no adjustment is needed.

To explicitly select `-O2` with GNU make, append this line to your active
personal Makevars file, preserving its existing contents:

```make
override CXX17FLAGS += -O2
```

This file is usually `~/.R/Makevars` on Linux/macOS or `~/.R/Makevars.win` on
Windows with Rtools; see the [R installation manual](https://cran.r-project.org/doc/manuals/r-release/R-admin.html#Customizing-package-compilation)
for platform-specific files and `R_MAKEVARS_USER` overrides. The setting applies
to subsequent C++17 package builds, including those installed with `devtools`.

After changing the flags, reinstall with:

```r
devtools::install_github("skswaminathan/lightRF", force = TRUE)
```

Restart R if `lightRF` was already loaded.

</details>

## Usage

Once the package is installed, we can fit a regression forest to predict fuel
economy from the other variables in `mtcars`.

```r
library(lightRF)

x <- mtcars[-1]
fit <- lightRF(x, mtcars$mpg, num.trees = 100, seed = 1,
               importance = "permutation")

predict(fit, x)   # Predictions from all trees
predict(fit)      # Out-of-bag predictions for the training observations
fit$oob_error     # Out-of-bag mean squared error
importance(fit)   # Mean increase in tree-level out-of-bag MSE after permutation
```

An observation's out-of-bag (OOB) prediction uses only trees whose training
samples excluded it. By default, `lightRF()` computes OOB error during fitting.
Set `oob.error = FALSE` to skip this calculation. To measure importance by the
impurity reduction at accepted splits, use `importance = "impurity"`.

Predictors can be a dense matrix or a data frame with finite numeric or logical
entries. For a single predictor, supply a vector. To obtain a prediction from
each tree for each observation, supply the predictors and set `predict.all = TRUE`.

```r
fit_one <- lightRF(mtcars$wt, mtcars$mpg, seed = 1)
predict(fit_one, c(2.5, 3.5))

tree_predictions <- predict(fit, x, predict.all = TRUE)  # Observations by trees
```

A numeric response, including a vector of zeros and ones, selects regression.
For binary classification, supply the class labels as a factor. In this example
the response distinguishes two species of iris. The default prediction gives
the class label, and `type = "prob"` gives the fraction of trees voting for
each class.

```r
flowers <- droplevels(subset(iris, Species != "virginica"))
classifier <- lightRF(flowers[1:4], flowers$Species, seed = 2026)
predict(classifier, flowers[1:4])
predict(classifier, flowers[1:4], type = "prob")
```

A training fold containing one observed class yields a constant classifier.
See `?lightRF` for the treatment of unused factor levels and the full set of
fitting arguments. The installed vignette illustrates how to interpret OOB
error and predictor importance on these data.

```r
vignette("getting-started", package = "lightRF")
```

By default, the split search uses one random start per candidate predictor.
To use the hybrid search, set the node-size cutoff with `n_hybrid`. For
example, `gd_args = list(n_hybrid = 250)` uses exhaustive CART search in
nodes with at most 250 sampled observations and gradient search in larger nodes.
Predictors are sorted once by default. Each tree keeps its sample IDs in
one array. Children occupy two adjacent ranges, and the split search
prepares sorted views only for the predictors sampled at a node. When memory is limited,
`gd_args = list(presort = FALSE)` sorts them separately at each node.
Use `num.threads` to specify the number of threads for fitting or prediction.

## Development

To build the vignette and run the package checks, install the development
dependencies in R.

```r
install.packages(c("Rcpp", "testthat", "knitr", "markdown"))
```

From the package directory, build the source archive and check it. The tests
generate their own data.

```sh
R CMD build .
R CMD check --no-manual lightRF_1.0.tar.gz
```

After changing a C++ interface exported through Rcpp, run
`Rscript -e 'Rcpp::compileAttributes(".")'` before building.

## References

Maintainer: Shreyas Swaminathan <sks282@cornell.edu>

Please cite our [paper](https://arxiv.org/abs/2612.10101) if you use `lightRF`
in your research.

```bibtex
@misc{swaminathan2026lightrf,
  title = {{lightRF}: Accelerating Random Forests with Continuous Optimization},
  author = {Shreyas Swaminathan and Sumanta Basu},
  year = {2026},
  eprint = {2612.10101},
  archivePrefix = {arXiv},
  primaryClass = {stat.ML},
  url = {https://arxiv.org/abs/2612.10101}
}
```

## License

`lightRF` is licensed under the [GNU General Public License v3.0](LICENSE.md)
(GPL-3.0-only).
