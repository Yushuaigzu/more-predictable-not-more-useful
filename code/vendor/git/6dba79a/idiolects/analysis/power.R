# Power analysis from the E2 pilot (plan Section 4). Fills σ_u, power and chosen n in T03.
#   Rscript analysis/power.R [nsim=500] [cores=16]
#   Rscript analysis/power.R nsim cores --diagnostic task comma_separated_sizes output.csv
# Simulates the full 6x6 design with the pilot's variance components; beta_self is set to the
# logit shift that gives +3 pp at the pilot's mean success. Test: one-sided p < 0.0167.
suppressPackageStartupMessages({ library(lme4); library(data.table); library(parallel) })
a <- commandArgs(trailingOnly = TRUE)
NSIM <- if (length(a) >= 1) as.integer(a[1]) else 500
CORES <- if (length(a) >= 2) as.integer(a[2]) else 16
ROOT <- normalizePath(file.path(dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))), ".."))
RES <- Sys.getenv("IDIOLECTS_RESULTS", unset = file.path(ROOT, "results"))
LBL <- c(alfworld = "T1 ALF", musique = "T2 MSQ", longmemeval = "T3 LME")
diagnostic <- length(a) >= 3 && a[3] == "--diagnostic"
tasks <- names(LBL)
if (diagnostic) {
  if (length(a) != 6 || !a[4] %in% tasks) stop("Expected a task, sample sizes and an output CSV")
  tasks <- a[4]
  sizes <- as.integer(strsplit(a[5], ",", fixed=TRUE)[[1]])
  if (anyNA(sizes) || any(sizes <= 0) || anyDuplicated(sizes)) stop("Invalid diagnostic sample sizes")
}
source_cells <- function(tid, rows, cols, values) {
  p <- file.path(RES, "cells", paste0(tid, ".csv"))
  new <- data.table(row = rows, col = cols, value = values)
  if (file.exists(p)) { old <- fread(p, colClasses = "character"); old <- old[!new, on = .(row, col)]; new <- rbind(old, new) }
  fwrite(new, p)
}
options(contrasts = c("contr.sum", "contr.poly"))
D <- fread(file.path(RES, "E2", "glmm_input.csv"))[budget == "medium"]
r <- c(); cc <- c(); v <- c()
for (t in tasks) {
  d <- D[task == t]
  m <- glmer(success ~ self + writer + reader + (1 | instance_id), data = d, family = binomial,
             control = glmerControl(optimizer = "bobyqa"))
  su <- sqrt(VarCorr(m)$instance_id[1])
  fe <- fixef(m)
  sd_w <- sd(c(fe[grep("^writer", names(fe))], -sum(fe[grep("^writer", names(fe))])))
  sd_r <- sd(c(fe[grep("^reader", names(fe))], -sum(fe[grep("^reader", names(fe))])))
  pbar <- mean(d$success)
  if (pbar <= 0 || pbar >= .97) stop("Pilot is at floor/ceiling; resolve E2 before power analysis")
  # Calibrate the marginal effect, including the fitted heterogeneity.
  eta_grid <- qnorm(((1:10001)-.5)/10001) * sqrt(su^2 + sd_w^2 + sd_r^2)
  marginal <- function(b) mean(plogis(b + eta_grid))
  b0 <- uniroot(function(b) marginal(b)-pbar, c(-30, 30))$root
  sim_one <- function(n, seed, delta=.03) {
    set.seed(seed)
    bself <- uniroot(function(b) marginal(b0+b)-pbar-delta, c(0, 30))$root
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
                    data = g, family = binomial, nAGQ = 0)), error=function(e) NULL)
    if (is.null(mm)) return(c(reject=0, failed=1))
    z <- unname(fixef(mm)["self"] / sqrt(diag(as.matrix(vcov(mm))))["self"])
    if (!is.finite(z)) return(c(reject=0, failed=1))
    c(reject=as.integer(pnorm(z, lower.tail = FALSE) < 0.05 / 3), failed=0)
  }
  estimate_power <- function(n, delta=.03) {
    sims <- do.call(rbind, mclapply(1:NSIM, function(s) sim_one(n, 13+s, delta), mc.cores=CORES))
    if (mean(sims[,"failed"]) > .05) stop("More than 5% power simulations failed to fit")
    mean(sims[,"reject"])
  }
  if (diagnostic) {
    pw <- vapply(sizes, estimate_power, numeric(1))
    fwrite(data.table(task=t, n=sizes, power=pw, nsim=NSIM, instance_sd=su,
                      simulated_family_logit=0, target_marginal_delta_pp=3), a[6])
    next
  }
  # LME has 500 questions total, of which 60 are held out for the pilot.
  candidates <- if (t == "longmemeval") c(300, 400, 440) else c(300, 400, 500)
  pw <- sapply(candidates, estimate_power)
  chosen <- candidates[which(pw >= .8)[1]]
  mde <- NA_real_
  if (is.na(chosen)) {
    chosen <- max(candidates)
    low <- .03; high <- min(.15, .999-pbar)
    if (estimate_power(chosen, high) < .8) stop("MDE search did not bracket 80% power")
    for (iter in 1:6) {
      mid <- (low+high)/2
      if (estimate_power(chosen, mid) >= .8) high <- mid else low <- mid
    }
    mde <- high
  }
  report <- data.table(task=t, n=candidates, power=pw, nsim=NSIM, chosen=chosen, mde_pp=100*mde,
                       simulated_family_logit=0, target_marginal_delta_pp=3)
  dir.create(file.path(RES,"E2"), recursive=TRUE, showWarnings=FALSE)
  fwrite(report, file.path(RES,"E2",paste0("power_",t,".csv")))
  r <- c(r, rep(LBL[t], 5))
  cc <- c(cc, "Instance SD σ_u (logit)", "Power, n = 300", "Power, n = 400", "Power, n = 500", "Chosen n")
  v <- c(v, sprintf("%.2f", su), sprintf("%.2f", pw[1]), sprintf("%.2f", pw[2]),
         if (t == "longmemeval") "—" else sprintf("%.2f", pw[3]),
         if (is.na(mde)) as.character(chosen) else sprintf("%d (MDE %.1f pp)",chosen,100*mde))
  cat(LBL[t], ": power", pw, "\n")
}
if (!diagnostic) source_cells("T03", r, cc, v)
