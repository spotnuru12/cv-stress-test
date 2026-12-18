# Factorial analysis of the recognition experiment.
# Run from the project folder:  Rscript analysis/analysis.R

runs <- read.csv("results/runs.csv")
dir.create("results/figures", showWarnings = FALSE)
sink("results/analysis_output.txt", split = TRUE)

runs$replicate <- factor(runs$replicate)
runs$Lighting   <- factor(runs$A, levels = c(-1, 1), labels = c("Lights on", "Dim"))
runs$Clutter    <- factor(runs$B, levels = c(-1, 1), labels = c("Clear", "Cluttered"))
runs$Motion     <- factor(runs$C, levels = c(-1, 1), labels = c("Still", "Pan"))
runs$Recognizer <- factor(runs$D, levels = c(-1, 1), labels = c("YOLO", "VLM"))

cat("==== Treatment means (2 replicates each) ====\n")
print(aggregate(cbind(mean_correct, sd_correct, mean_false, mean_latency_s) ~
                  Lighting + Clutter + Motion + Recognizer, data = runs, FUN = mean))

half_normal <- function(effects, title) {
  a <- sort(abs(effects))
  n <- length(a)
  q <- qnorm(0.5 + 0.5 * (seq_len(n) - 0.5) / n)
  plot(q, a, pch = 19, xlab = "Half-normal quantiles", ylab = "Absolute effect",
       main = title, xlim = c(0, max(q) * 1.15))
  text(q, a, names(a), pos = 4, cex = 0.7)
}

analyze <- function(response, label) {
  cat("\n\n==================== ", label, " ====================\n")
  f <- as.formula(paste(response, "~ replicate + A * B * C * D"))
  fit <- lm(f, data = runs)

  # With -1/+1 coding, a factorial effect is twice its regression coefficient
  keep <- !grepl("replicate|Intercept", names(coef(fit)))
  effects <- 2 * coef(fit)[keep]
  ci <- 2 * confint(fit)[keep, ]
  cat("\nFactorial effects with 95% confidence intervals:\n")
  print(round(cbind(effect = effects, lower = ci[, 1], upper = ci[, 2]), 3))

  cat("\nANOVA table:\n")
  print(anova(fit))
  cat("\nResidual standard error:", round(summary(fit)$sigma, 4),
      " R-squared:", round(summary(fit)$r.squared, 4), "\n")

  png(paste0("results/figures/halfnormal_", response, ".png"), 700, 550, res = 110)
  half_normal(effects, paste("Half-normal plot:", label))
  dev.off()

  png(paste0("results/figures/residuals_", response, ".png"), 1000, 480, res = 110)
  par(mfrow = c(1, 2))
  plot(fitted(fit), resid(fit), pch = 19, xlab = "Fitted values", ylab = "Residuals",
       main = paste("Residuals vs fitted:", label))
  abline(h = 0, lty = 2)
  qqnorm(resid(fit), pch = 19, main = "Normal Q-Q plot of residuals")
  qqline(resid(fit))
  dev.off()

  png(paste0("results/figures/interactions_", response, ".png"), 1300, 480, res = 110)
  par(mfrow = c(1, 3))
  y <- runs[[response]]
  interaction.plot(runs$Lighting, runs$Recognizer, y, xlab = "Lighting",
                   ylab = label, trace.label = "Recognizer", lwd = 2)
  interaction.plot(runs$Clutter, runs$Recognizer, y, xlab = "Clutter",
                   ylab = label, trace.label = "Recognizer", lwd = 2)
  interaction.plot(runs$Motion, runs$Recognizer, y, xlab = "Camera motion",
                   ylab = label, trace.label = "Recognizer", lwd = 2)
  dev.off()

  cat("\nTukey comparisons, recognizer by each condition:\n")
  f2 <- as.formula(paste(response, "~ replicate + Lighting * Clutter * Motion * Recognizer"))
  a <- aov(f2, data = runs)
  print(TukeyHSD(a, c("Lighting:Recognizer", "Clutter:Recognizer", "Motion:Recognizer")))
}

analyze("mean_correct", "Targets found (of 6)")
analyze("mean_false", "False objects per frame")
analyze("sd_correct", "Frame-to-frame SD of targets found")

cat("\n\n==== Latency (seconds per frame) by recognizer ====\n")
print(aggregate(mean_latency_s ~ Recognizer, data = runs,
                FUN = function(x) round(c(mean = mean(x), sd = sd(x)), 3)))
sink()
