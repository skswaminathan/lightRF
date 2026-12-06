# ------------------------------------------------------------------------------
# This file is part of lightRF.
# Copyright (C) 2026 Shreyas Swaminathan
# SPDX-License-Identifier: GPL-3.0-only
# Licensed under GNU GPL version 3. See LICENSE.md for the full license.
# ------------------------------------------------------------------------------

importance <- function(x, ...) {
  UseMethod("importance")
}

importance.lightRF <- function(x, ...) {
  if (length(list(...))) {
    stop("Additional importance arguments in ... are not supported; choose importance when fitting.",
      call. = FALSE)
  }
  if (is.null(x$variable_importance)) {
    stop("Fit with importance = 'impurity' or 'permutation' first.", call. = FALSE)
  }
  x$variable_importance
}
