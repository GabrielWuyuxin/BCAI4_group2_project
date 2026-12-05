# Shared implementation: participant-centered associations only.
# CR1 cluster-robust slope variance; two-sided t test with G-1 degrees of freedom.
run_correlation <- function(stem, x, y, xlab, ylab, expected_slope, expected_p, multiline = TRUE) {
  script <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1])
  here <- dirname(normalizePath(script, winslash = "/"))
  args <- commandArgs(trailingOnly = TRUE)
  check_only <- "--check-only" %in% args
  out_arg <- grep("^--output-dir=", args, value = TRUE)
  out <- if (length(out_arg)) sub("^--output-dir=", "", out_arg[1]) else here
  dir.create(out, showWarnings = FALSE, recursive = TRUE)
  d <- read.csv(file.path(here, "..", "data_preprocessing", "processed_data", "correlation",
                          "lagged_reward_physiology_performance.csv"),
                check.names = FALSE, fileEncoding = "UTF-8-BOM")
  d <- d[d$task == "Paintings", ]
  z <- d[complete.cases(d[, c("trueID", x, y)]), c("trueID", x, y)]
  xv <- z[[x]] - ave(z[[x]], z$trueID, FUN = mean)
  yv <- z[[y]] - ave(z[[y]], z$trueID, FUN = mean)
  n <- nrow(z); g <- length(unique(z$trueID)); k <- g + 1L
  slope <- sum(xv * yv) / sum(xv^2)
  score <- tapply(xv * (yv - slope * xv), z$trueID, sum)
  variance <- (g / (g - 1)) * ((n - 1) / (n - k)) * sum(score^2) / sum(xv^2)^2
  p <- 2 * pt(abs(slope / sqrt(variance)), df = g - 1, lower.tail = FALSE)
  stopifnot(n == 409L, g == 36L, sprintf("%.4f", slope) == expected_slope,
            trimws(format(p, digits = 3, scientific = FALSE)) == expected_p)
  stats <- data.frame(panel = stem, task = "Paintings", x = x, y = y,
                      analysis = "within-person centered", n = n, participants = g,
                      slope = slope, r = cor(xv, yv), cluster_robust_se = sqrt(variance),
                      cluster_robust_p = p)
  write.csv(stats, file.path(out, paste0(stem, "_statistics.csv")), row.names = FALSE)
  if (!check_only) {
    # Match the previous individual PDF design, scaled uniformly from 10 to 11 pt.
    cairo_pdf(file.path(out, paste0(stem, "_11pt.pdf")), width = 6.6 * 1.1,
              height = 4 * 1.1, pointsize = 11, bg = "white")
    layout(matrix(1:2, nrow = 1), widths = c(4.8, 1.35))
    par(family = "sans", mar = if (multiline) c(4.8, 4.8, 0.8, 0.7) else c(4.1, 4.3, 0.8, 0.7),
        mgp = c(2.55, 0.65, 0), tcl = -0.25, fg = "#303943")
    suffix <- if (multiline) "\n(within-person deviation)" else " (within-person deviation)"
    plot(xv, yv, type = "n", xlab = paste0(xlab, suffix), ylab = paste0(ylab, suffix), bty = "l", las = 1)
    abline(h = 0, v = 0, col = "#BCC2C8", lty = 3)
    points(xv, yv, pch = 16, cex = 0.68, col = adjustcolor("#315A7D", alpha.f = 0.43))
    ends <- range(xv)
    lines(ends, mean(yv) + slope * (ends - mean(xv)), col = "#C45245", lwd = 2)
    par(mar = rep(0, 4)); plot.new(); plot.window(c(0, 1), c(0, 1), xaxs = "i", yaxs = "i")
    text(0.02, c(0.55, 0.48), c(sprintf("Slope = %.4f", slope), paste("P =", format(p, digits = 3, scientific = FALSE))), adj = 0, cex = 1)
    dev.off()
  }
  print(stats, row.names = FALSE)
  invisible(stats)
}
