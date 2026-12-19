# Power analysis from the E2 pilot (plan Section 4; updated by C4, C5, C9). Fills σ_u, power and chosen n in T03.
#   Rscript analysis/power.R [nsim=500] [cores=16]
#   Rscript analysis/power.R nsim cores --diagnostic task comma_separated_sizes output.csv
# Simulates the full 6x6 design with the pilot's variance components; beta_self is set to the
# logit shift that gives +3 pp at the pilot's mean success. Test: one-sided p < 0.0167.
# C4/C9: excludes LME abstention (_abs) items from primary GLMM/power; simulates LME at effective
#        non-_abs n = c(282, 376, 414) (matching frozen 300/400/440 splits) and reports effective_n.
# C5: guards against convergence/singularity/separation; caps/flags σ_u (>5.0), fitted |β_self| (>2.0),
#     and calibrated β_self (>2.0); excludes singular/non-converged simulation fits; reports NA when degenerate.
suppressPackageStartupMessages({ library(lme4); library(data.table); library(parallel) })
a <- commandArgs(trailingOnly = TRUE)
NSIM <- if (length(a) >= 1) as.integer(a[1]) else 500
CORES <- if (length(a) >= 2) as.integer(a[2]) else 16
ROOT <- normalizePath(file.path(dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))), ".."))
RES <- Sys.getenv("IDIOLECTS_RESULTS", unset = file.path(ROOT, "results"))
LBL <- c(alfworld = "T1 ALF", musique = "T2 MSQ", longmemeval = "T3 LME")
MAX_SU <- 5.0
MAX_BSELF <- 2.0
MAX_SEPARATED_FRAC <- 0.70
MIN_MIXED_INSTANCES <- 5L

diagnostic <- length(a) >= 3 && a[3] == "--diagnostic"
tasks <- names(LBL)
if (diagnostic) {
  if (length(a) != 6 || !a[4] %in% tasks) stop("Expected a task, sample sizes and an output CSV")
  tasks <- a[4]
  sizes <- as.integer(strsplit(a[5], ",", fixed=TRUE)[[1]])
  if (anyNA(sizes) || any(sizes <= 0) || anyDuplicated(sizes)) stop("Invalid diagnostic sample sizes")
}

is_lme_abs <- function(dt) {
  is_lme <- dt$task == "longmemeval"
  by_id <- grepl("_abs$", as.character(dt$instance_id))
  by_grp <- if ("group" %in% names(dt)) !is.na(dt$group) & dt$group == "Abstention" else rep(FALSE, nrow(dt))
  is_lme & (by_id | by_grp)
}

source_cells <- function(tid, rows, cols, values) {
  p <- file.path(RES, "cells", paste0(tid, ".csv"))
  dir.create(dirname(p), showWarnings = FALSE, recursive = TRUE)
  new <- data.table(row = rows, col = cols, value = values)
  if (file.exists(p)) { old <- fread(p, colClasses = "character"); old <- old[!new, on = .(row, col)]; new <- rbind(old, new) }
  fwrite(new, p)
}

options(contrasts = c("contr.sum", "contr.poly"))
D <- fread(file.path(RES, "E2", "glmm_input.csv"))[budget == "medium"]
r <- c(); cc <- c(); v <- c()
for (t in tasks) {
  d_all <- D[task == t]
  abs_mask <- is_lme_abs(d_all)
  d_abs <- d_all[abs_mask]
  d <- d_all[!abs_mask]
  n_abs <- uniqueN(d_abs$instance_id)
  abs_mean <- if (nrow(d_abs) > 0) mean(d_abs$success) else NA_real_

  by_i <- d[, .(s = sum(success), k = .N), by = instance_id]
  n_mixed <- sum(by_i$s > 0 & by_i$s < by_i$k)
  sep_frac <- mean(by_i$s == 0 | by_i$s == by_i$k)
  pbar <- mean(d$success)

  reasons <- character()
  if (pbar <= 0 || pbar >= .97) reasons <- c(reasons, sprintf("floor_or_ceiling(pbar=%.4f)", pbar))
  if (sep_frac > MAX_SEPARATED_FRAC || n_mixed < MIN_MIXED_INSTANCES) {
    reasons <- c(reasons, sprintf("separation(sep_frac=%.2f,mixed=%d)", sep_frac, n_mixed))
  }

  m <- tryCatch(
    suppressWarnings(glmer(success ~ self + writer + reader + (1 | instance_id), data = d, family = binomial,
                           control = glmerControl(optimizer = "bobyqa"))),
    error = function(e) NULL
  )
  su <- NA_real_; sd_w <- NA_real_; sd_r <- NA_real_
  fitted_bself <- NA_real_; b0 <- NA_real_; bself_cal <- NA_real_
  if (is.null(m)) {
    reasons <- c(reasons, "glmer_error")
  } else {
    if (length(m@optinfo$conv$lme4$messages) > 0 ||
        (!is.null(m@optinfo$conv$opt) && m@optinfo$conv$opt != 0)) {
      reasons <- c(reasons, "convergence_warning")
    }
    if (isSingular(m)) reasons <- c(reasons, "singular_fit")
    su <- sqrt(VarCorr(m)$instance_id[1])
    fe <- fixef(m)
    fitted_bself <- unname(fe["self"])
    sd_w <- sd(c(fe[grep("^writer", names(fe))], -sum(fe[grep("^writer", names(fe))])))
    sd_r <- sd(c(fe[grep("^reader", names(fe))], -sum(fe[grep("^reader", names(fe))])))
    if (!is.finite(su) || su > MAX_SU) reasons <- c(reasons, sprintf("sigma_u_exceeds_cap(%.2f>%.1f)", su, MAX_SU))
    if (!is.finite(fitted_bself) || abs(fitted_bself) > MAX_BSELF) {
      reasons <- c(reasons, sprintf("fitted_beta_self_exceeds_cap(%.2f>%.1f)", abs(fitted_bself), MAX_BSELF))
    }
    if (is.finite(su) && is.finite(sd_w) && is.finite(sd_r) && pbar > 0 && pbar < .97) {
      eta_grid <- qnorm(((1:10001)-.5)/10001) * sqrt(su^2 + sd_w^2 + sd_r^2)
      marginal <- function(b) mean(plogis(b + eta_grid))
      b0 <- tryCatch(uniroot(function(b) marginal(b)-pbar, c(-30, 30))$root, error = function(e) NA_real_)
      if (is.finite(b0)) {
        bself_cal <- tryCatch(uniroot(function(b) marginal(b0+b)-pbar-0.03, c(0, 30))$root, error = function(e) NA_real_)
      }
      if (!is.finite(b0) || !is.finite(bself_cal)) {
        reasons <- c(reasons, "calibration_failed")
      } else if (bself_cal > MAX_BSELF) {
        reasons <- c(reasons, sprintf("calibrated_beta_self_exceeds_cap(%.2f>%.1f)", bself_cal, MAX_BSELF))
      }
    }
  }

  degenerate <- length(reasons) > 0
  # C9: frozen LME test split has 300 items = 282 non-_abs (+18 _abs); simulate at effective non-_abs n.
  if (diagnostic) {
    eff_candidates <- sizes
    nom_candidates <- sizes
  } else if (t == "longmemeval") {
    eff_candidates <- c(282L, 376L, 414L)
    nom_candidates <- c(300L, 400L, 440L)
  } else {
    eff_candidates <- c(300L, 400L, 500L)
    nom_candidates <- c(300L, 400L, 500L)
  }

  sim_fail_rates <- rep(NA_real_, length(eff_candidates))
  if (degenerate) {
    warning(sprintf("[power.R] %s: degenerate pilot GLMM (%s); reporting power=NA", LBL[t], paste(reasons, collapse = ";")))
    pw <- rep(NA_real_, length(eff_candidates))
    chosen_eff <- NA_integer_; chosen_nom <- NA_integer_
    mde <- NA_real_
  } else {
    sim_one <- function(n, seed, bself) {
      set.seed(seed)
      we <- rnorm(6, 0, sd_w); re <- rnorm(6, 0, sd_r); u <- rnorm(n, 0, su)
      g <- CJ(i = 1:n, w = 1:6, r = 1:6)
      g[, eta := b0 + we[w] + re[r] + u[i] + bself * (w == r)]
      g[, y := rbinom(.N, 1, plogis(eta))]
      fam <- c("qwen", "qwen", "mistral", "mistral", "llama", "gemma")
      g[, `:=`(self = as.integer(w == r), same_family = as.integer(fam[w] == fam[r] & w != r),
               writer = factor(w), reader = factor(r), inst = factor(i))]
      # Pilot has three distinct families; simulate family beta=0 but estimate the
      # family term in the six-model design, exactly as in the confirmatory model.
      mm <- tryCatch(suppressWarnings(glmer(y ~ self + same_family + writer + reader + (1 | inst),
                      data = g, family = binomial, nAGQ = 0)), error = function(e) NULL)
      if (is.null(mm) || isSingular(mm) || length(mm@optinfo$conv$lme4$messages) > 0 ||
          (!is.null(mm@optinfo$conv$opt) && mm@optinfo$conv$opt != 0)) {
        return(c(reject = 0, failed = 1))
      }
      z <- unname(fixef(mm)["self"] / sqrt(diag(as.matrix(vcov(mm))))["self"])
      if (!is.finite(z)) return(c(reject = 0, failed = 1))
      c(reject = as.integer(pnorm(z, lower.tail = FALSE) < 0.05 / 3), failed = 0)
    }
    estimate_power <- function(n, delta = .03) {
      bself <- tryCatch(uniroot(function(b) marginal(b0+b)-pbar-delta, c(0, 30))$root, error = function(e) NA_real_)
      if (!is.finite(bself) || bself > MAX_BSELF) return(c(power = NA_real_, fail_rate = 1.0))
      sims <- do.call(rbind, mclapply(1:NSIM, function(s) sim_one(n, 13+s, bself), mc.cores = CORES))
      fr <- mean(sims[, "failed"])
      if (fr > .05) return(c(power = NA_real_, fail_rate = fr))
      valid <- sims[, "failed"] == 0
      c(power = mean(sims[valid, "reject"]), fail_rate = fr)
    }
    res_mat <- sapply(eff_candidates, estimate_power)
    pw <- as.numeric(res_mat["power", ])
    sim_fail_rates <- as.numeric(res_mat["fail_rate", ])
    if (any(is.na(pw))) {
      degenerate <- TRUE
      reasons <- c(reasons, sprintf("sim_fit_failures(max_fail=%.2f)", max(sim_fail_rates, na.rm = TRUE)))
      warning(sprintf("[power.R] %s: >5%% singular/failed simulated fits; reporting power=NA", LBL[t]))
      chosen_eff <- NA_integer_; chosen_nom <- NA_integer_; mde <- NA_real_
    } else {
      idx_ok <- which(pw >= .8)[1]
      chosen_eff <- if (diagnostic) NA_integer_ else eff_candidates[idx_ok]
      chosen_nom <- if (diagnostic) NA_integer_ else nom_candidates[idx_ok]
      mde <- NA_real_
      if (!diagnostic && is.na(chosen_eff)) {
        chosen_eff <- max(eff_candidates)
        chosen_nom <- max(nom_candidates)
        low <- .03; high <- min(.15, .999-pbar)
        hi_pw <- estimate_power(chosen_eff, high)["power"]
        if (is.na(hi_pw) || hi_pw < .8) {
          mde <- NA_real_
        } else {
          for (iter in 1:6) {
            mid <- (low+high)/2
            mpw <- estimate_power(chosen_eff, mid)["power"]
            if (!is.na(mpw) && mpw >= .8) high <- mid else low <- mid
          }
          mde <- high
        }
      }
    }
  }

  reason_str <- paste(reasons, collapse = ";")
  report <- data.table(
    task = t, n = nom_candidates, effective_n = eff_candidates,
    power = pw, sim_fail_rate = sim_fail_rates, nsim = NSIM,
    instance_sd = su, fitted_bself = fitted_bself, calibrated_bself = bself_cal,
    separated_cluster_frac = sep_frac, mixed_instances = n_mixed,
    degenerate = degenerate, degenerate_reason = reason_str,
    n_abstention_excluded = n_abs, abstention_mean = abs_mean,
    simulated_family_logit = 0, target_marginal_delta_pp = 3
  )
  if (diagnostic) {
    fwrite(report, a[6])
    next
  }
  report[, `:=`(chosen = chosen_nom, chosen_effective_n = chosen_eff, mde_pp = 100 * mde)]
  dir.create(file.path(RES, "E2"), recursive = TRUE, showWarnings = FALSE)
  fwrite(report, file.path(RES, "E2", paste0("power_", t, ".csv")))

  fmt_pw <- function(x) if (is.na(x)) "NA" else sprintf("%.2f", x)
  su_lbl <- if (!is.finite(su)) "NA" else if (degenerate) sprintf("%.2f (flagged)", su) else sprintf("%.2f", su)
  if (degenerate || is.na(chosen_nom)) {
    chosen_lbl <- "NA"
  } else if (t == "longmemeval") {
    chosen_lbl <- if (is.na(mde)) sprintf("%d (eff. %d)", chosen_nom, chosen_eff) else sprintf("%d (eff. %d; MDE %.1f pp)", chosen_nom, chosen_eff, 100 * mde)
  } else {
    chosen_lbl <- if (is.na(mde)) as.character(chosen_nom) else sprintf("%d (MDE %.1f pp)", chosen_nom, 100 * mde)
  }

  r <- c(r, rep(LBL[t], 5))
  cc <- c(cc, "Instance SD σ_u (logit)", "Power, n = 300", "Power, n = 400", "Power, n = 500", "Chosen n")
  v <- c(v, su_lbl, fmt_pw(pw[1]), fmt_pw(pw[2]),
         if (t == "longmemeval") "—" else fmt_pw(pw[3]),
         chosen_lbl)
  cat(LBL[t], ": power", pw, if (degenerate) paste0(" [DEGENERATE: ", reason_str, "]") else "", "\n")
}
if (!diagnostic) source_cells("T03", r, cc, v)
