# Reference NormLRT, following the DepMap portal code
# (https://gist.github.com/pgm/92bf5b9e3c80187da1ed14618abc4dc9, LRT.R).
# Used only to validate the Python port in src/depsel/normlrt.py.
#
# Usage: Rscript normlrt_reference.R input.csv output.csv
#   input.csv: one column per gene, one row per cell line, NA for missing.
#   output.csv: gene, normlrt_r, loglik_skew_t_r, loglik_normal_r, used_fallback

suppressPackageStartupMessages({
  library(sn)
  library(MASS)
})

min_length <- 10
nu_range <- c(2, 5, 10, 25, 50, 100, 250, 500, 1000)

# sn prints optimiser diagnostics ("score(dp): ...") when it does not converge;
# capture them so the output stays readable. Results are unchanged.
quiet <- function(expr) {
  out <- NULL
  invisible(capture.output(out <- suppressWarnings(expr)))
  out
}

st_loglik_default <- function(vec) {
  fit <- quiet(selm(data ~ 1, family = "ST", data = data.frame(data = vec)))
  as.numeric(logLik(fit))
}

# Portal fallback: fit with nu fixed, then refit with nu free from there.
st_loglik_init <- function(vec, starting_nu) {
  df <- data.frame(data = vec)
  init_mod <- quiet(selm(data ~ 1, family = "ST", data = df,
                         fixed.param = list(nu = starting_nu)))
  fit <- quiet(selm(data ~ 1, family = "ST", data = df,
                    start = c(coef(init_mod, param.type = "DP"),
                              list(nu = starting_nu))))
  as.numeric(logLik(fit))
}

lrt_test <- function(vec) {
  vec <- vec[!is.na(vec)]
  if (length(vec) < min_length) return(c(NA, NA, NA, NA))
  used_fallback <- 0
  st_LL <- tryCatch(st_loglik_default(vec), error = function(e) NA)
  if (is.na(st_LL)) {
    used_fallback <- 1
    for (nu in nu_range) {
      r <- try(st_loglik_init(vec, nu), silent = TRUE)
      if (!inherits(r, "try-error")) { st_LL <- r; break }
    }
  }
  n_LL <- suppressWarnings(fitdistr(vec, "normal")$loglik)
  stat <- if (is.na(st_LL)) NA else 2 * (st_LL - n_LL)
  c(stat, st_LL, n_LL, used_fallback)
}

args <- commandArgs(trailingOnly = TRUE)
dat <- read.csv(args[1], check.names = FALSE)
res <- t(vapply(dat, lrt_test, numeric(4)))
out <- data.frame(gene = colnames(dat), res, check.names = FALSE)
colnames(out) <- c("gene", "normlrt_r", "loglik_skew_t_r", "loglik_normal_r", "used_fallback")
write.csv(out, args[2], row.names = FALSE)
