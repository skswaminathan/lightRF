## ----setup, include=FALSE-----------------------------------------------------
knitr::opts_chunk$set(
  collapse = TRUE,
  comment = "#>",
  error = FALSE,
  fig.width = 6.5,
  fig.height = 4,
  fig.align = "center",
  dpi = 120
)
library(lightRF)

## ----regression-fit-----------------------------------------------------------
x <- mtcars[c("wt", "hp", "disp", "qsec")]
y <- mtcars$mpg

fit <- lightRF(
  x, y,
  num.trees = 150,
  mtry = 2,
  seed = 2026,
  num.threads = 1,
  importance = "permutation"
)
fit

## ----single-predictor---------------------------------------------------------
fit_one <- lightRF(mtcars$wt, y, num.trees = 100, seed = 2026, num.threads = 1)
predict(fit_one, c(2.5, 3.5))

## ----oob-summary--------------------------------------------------------------
oob_predictions <- predict(fit)
data.frame(
  MSE = fit$oob_mse,
  RMSE = fit$oob_rmse,
  R_squared = fit$oob_r_squared,
  covered_rows = sum(fit$oob_counts > 0),
  total_rows = length(y)
)

## ----oob-plot, fig.cap="Observed and out-of-bag predicted fuel economy for cars in mtcars. The dashed line has intercept zero and slope one."----
covered <- fit$oob_counts > 0
limits <- range(y[covered], oob_predictions[covered])

plot(
  y[covered], oob_predictions[covered],
  xlim = limits, ylim = limits,
  xlab = "Observed fuel economy (mpg)",
  ylab = "OOB predicted fuel economy (mpg)",
  pch = 19, col = "#0072B2", las = 1, bty = "l"
)
abline(a = 0, b = 1, lty = 2, col = "#666666")

## ----permutation-importance---------------------------------------------------
permutation <- importance(fit)
data.frame(increase_in_OOB_MSE = sort(permutation, decreasing = TRUE))

## ----importance-plot, fig.cap="Mean change in out-of-bag MSE after permuting each of the four predictors of fuel economy."----
ordered <- sort(permutation)
labels <- c(
  wt = "Weight", hp = "Horsepower",
  disp = "Displacement", qsec = "Quarter-mile time"
)
local({
  old_par <- par(mar = c(4.5, 9, 1, 1))
  on.exit(par(old_par))
  barplot(
    ordered,
    names.arg = unname(labels[names(ordered)]),
    horiz = TRUE, las = 1, border = NA,
    col = ifelse(ordered >= 0, "#0072B2", "#D55E00"),
    xlab = "Increase in OOB MSE (mpg squared)"
  )
  abline(v = 0, col = "#666666")
})

## ----impurity-importance------------------------------------------------------
fit_impurity <- lightRF(
  x, y,
  num.trees = 150,
  mtry = 2,
  seed = 2026,
  num.threads = 1,
  importance = "impurity"
)

data.frame(
  feature = names(permutation),
  permutation_increase_in_MSE = unname(permutation),
  impurity_reduction_in_RSS = unname(importance(fit_impurity))
)

## ----regression-predict-------------------------------------------------------
new_cars <- data.frame(
  wt = c(2.5, 3.5),
  hp = c(110, 180),
  disp = c(160, 250),
  qsec = c(18, 17)
)
data.frame(new_cars, predicted_mpg = predict(fit, new_cars))

## ----individual-tree-predictions----------------------------------------------
tree_predictions <- predict(fit, new_cars, predict.all = TRUE)
dim(tree_predictions)
tree_predictions[, 1:5, drop = FALSE]

## ----save-model---------------------------------------------------------------
model_file <- tempfile(fileext = ".rds")
saveRDS(fit, model_file)
restored <- readRDS(model_file)
stopifnot(identical(predict(fit, new_cars), predict(restored, new_cars)))
unlink(model_file)

## ----classification-fit-------------------------------------------------------
flowers <- droplevels(subset(iris, Species != "virginica"))
flower_x <- flowers[1:4]
flower_y <- flowers$Species

set.seed(2026)
train_rows <- c(sample(1:50, 40), sample(51:100, 40))
test_rows <- setdiff(seq_len(nrow(flowers)), train_rows)

classifier <- lightRF(
  flower_x[train_rows, ], flower_y[train_rows],
  num.trees = 100,
  seed = 2026,
  num.threads = 1
)
classifier
classifier$oob_confusion

## ----classification-predict---------------------------------------------------
predicted <- predict(classifier, flower_x[test_rows, ])
vote_share <- predict(classifier, flower_x[test_rows, ], type = "prob")

head(data.frame(
  actual = flower_y[test_rows],
  predicted = predicted,
  versicolor_vote_share = vote_share[, "versicolor"]
))

table(actual = flower_y[test_rows], predicted = predicted)

## ----controls, eval=FALSE-----------------------------------------------------
# # Fit without OOB reporting or importance.
# fit_fast <- lightRF(x, y, oob.error = FALSE, importance = "none")
# 
# # Compute OOB error and accumulate the reduction in impurity at each split.
# fit_gains <- lightRF(x, y, oob.error = TRUE, importance = "impurity")
# 
# # Compute permutation importance and omit the OOB summaries.
# fit_permuted <- lightRF(x, y, oob.error = FALSE, importance = "permutation")

