# Confirmatory and exploratory logistic mixed models (plan Section 4).
#   Rscript analysis/glmm.R E2|E4|E6|E7|E9|E11|E12|E17
# Reads results/<exp>/glmm_input.csv written by the Python score stage; writes table cells
# into results/cells/<TableID>.csv (merged with what Python already wrote).
# Packages: lme4, glmmTMB (fallback), data.table.

suppressPackageStartupMessages({ library(lme4); library(data.table) })
args <- commandArgs(trailingOnly = TRUE)
EXP <- args[1]
ROOT <- normalizePath(file.path(dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))), ".."))
RES <- Sys.getenv("IDIOLECTS_RESULTS", unset = file.path(ROOT, "results"))
LBL <- c(alfworld = "T1 ALF", musique = "T2 MSQ", longmemeval = "T3 LME")
MNAMES <- c(M1 = "M1 Qwen3-8B", M2 = "M2 Qwen3-14B", M3 = "M3 Ministral-8B", M4 = "M4 Mistral-NeMo-12B",
            M5 = "M5 Llama-3.1-8B", M6 = "M6 Gemma-3-12B")

write_cells <- function(tid, rows, cols, values) {
  p <- file.path(RES, "cells", paste0(tid, ".csv"))
  dir.create(dirname(p), showWarnings = FALSE, recursive = TRUE)
  new <- data.table(row = rows, col = cols, value = values)
  if (file.exists(p)) {
    old <- fread(p, colClasses = "character", encoding = "UTF-8")
    old <- old[!new, on = .(row, col)]
    new <- rbind(old, new)
  }
  fwrite(new, p)
}
f2 <- function(x) sprintf("%.2f", x)
fp <- function(p) ifelse(p < 0.001, "<0.001", sprintf("%.3f", p))
or_ci <- function(m, term) {
  b <- fixef(m)[term]; se <- sqrt(diag(vcov(m)))[term]
  sprintf("%.2f [%.2f, %.2f]", exp(b), exp(b - 1.96 * se), exp(b + 1.96 * se))
}
logit_ci <- function(b, se) sprintf("%.2f [%.2f, %.2f]", b, b - 1.96 * se, b + 1.96 * se)
zstat <- function(m, term) fixef(m)[term] / sqrt(diag(vcov(m)))[term]

fit <- function(formula, d) {
  options(contrasts = c("contr.sum", "contr.poly"))
  m <- tryCatch(glmer(formula, data = d, family = binomial,
                      control = glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))),
                error = function(e) NULL)
  if (is.null(m) || length(m@optinfo$conv$lme4$messages) > 0) {
    message("glmer did not converge cleanly; refitting with glmmTMB (log this in the deviations log)")
    suppressPackageStartupMessages(library(glmmTMB))
    m2 <- glmmTMB(formula, data = d, family = binomial)
    if (!isTRUE(m2$sdr$pdHess) || m2$fit$convergence != 0) stop("Both GLMM optimizers failed; no inferential table cells written")
    return(structure(list(tmb = m2), class = "tmbwrap"))
  }
  m
}
fixef.tmbwrap <- function(object, ...) glmmTMB::fixef(object$tmb)$cond
vcov.tmbwrap <- function(object, ...) as.matrix(stats::vcov(object$tmb)$cond)
fixef <- function(object, ...) UseMethod("fixef")
fixef.default <- function(object, ...) lme4::fixef(object)
vcov <- function(object, ...) UseMethod("vcov")
vcov.default <- function(object, ...) as.matrix(stats::vcov(object))
unwrap <- function(m) if (inherits(m, "tmbwrap")) m$tmb else m
lrt <- function(m0, m1) {
  a <- logLik(unwrap(m0)); b <- logLik(unwrap(m1))
  df <- attr(b, "df") - attr(a, "df"); chi <- 2 * as.numeric(b - a)
  if (df <= 0 || !is.finite(chi) || chi < -1e-5) stop("Invalid nested-model likelihood-ratio comparison")
  pchisq(max(0, chi), df, lower.tail = FALSE)
}

re_sd <- function(m, grp) {
  vc <- if (inherits(m, "tmbwrap")) glmmTMB::VarCorr(m$tmb)$cond[[grp]] else lme4::VarCorr(m)[[grp]]
  sqrt(as.numeric(vc[1]))
}

prep <- function(d) {
  d[, `:=`(writer = factor(writer), reader = factor(reader), instance_id = factor(instance_id))]
  d
}
# C4: exclude LME abstention (_abs) items from primary handover-success GLMMs.
is_lme_abs <- function(d) {
  is_lme <- d$task == "longmemeval"
  by_id <- grepl("_abs$", as.character(d$instance_id))
  by_grp <- if ("group" %in% names(d)) !is.na(d$group) & d$group == "Abstention" else rep(FALSE, nrow(d))
  is_lme & (by_id | by_grp)
}
primary_only <- function(d) d[!is_lme_abs(d)]
ame <- function(m, d, var) {  # average marginal effect (pp), random effects at 0
  if (inherits(m, "tmbwrap")) m <- m$tmb
  d1 <- copy(d); d0 <- copy(d)
  d1[[var]] <- 1L; d0[[var]] <- 0L
  if (var == "self") { d1$same_family <- 0L; d0$same_family <- 0L }
  if (var == "same_family") { d1$self <- 0L; d0$self <- 0L }
  100 * mean(predict(m, d1, re.form = NA, type = "response") - predict(m, d0, re.form = NA, type = "response"))
}

base_formula <- success ~ self + same_family + writer + reader + (1 | instance_id)

if (EXP == "E2") {
  D <- prep(primary_only(fread(file.path(RES,"E2","glmm_input.csv"))[condition=="default" & budget=="medium"]))
  report <- list()
  for (t in names(LBL)) {
    d <- D[task==t]
    # The three pilot models are from different families, so a family term
    # would be constant and unidentifiable in this diagnostic fit.
    m <- fit(success ~ self + writer + reader + (1|instance_id), d)
    variance <- if (inherits(m,"tmbwrap")) glmmTMB::VarCorr(m$tmb)$cond$instance_id[1] else lme4::VarCorr(m)$instance_id[1]
    report[[t]] <- data.table(task=t, n=uniqueN(d$instance_id), beta_self=fixef(m)["self"],
                             se_self=sqrt(diag(vcov(m)))["self"], instance_sd=sqrt(variance),
                             backend=if (inherits(m,"tmbwrap")) "glmmTMB" else "lme4")
  }
  fwrite(rbindlist(report),file.path(RES,"E2","pilot_glmm.csv"))
  cat("Pilot model diagnostics written; no confirmatory table cells populated.\n")
}

if (EXP %in% c("E4", "E6")) {
  D <- prep(primary_only(fread(file.path(RES, "E4", "glmm_input.csv"))[condition == "default" & budget == "medium"]))
  ps <- c(); rows9 <- c(); cols9 <- c(); vals9 <- c()
  r12 <- c(); c12 <- c(); v12 <- c()
  for (t in names(LBL)) {
    d <- D[task == t]
    m <- fit(base_formula, d)
    z <- zstat(m, "self"); p1 <- pnorm(z, lower.tail = FALSE); ps[t] <- p1
    rows9 <- c(rows9, LBL[t], LBL[t]); cols9 <- c(cols9, "β_self odds ratio [95% CI]", "One-sided p")
    vals9 <- c(vals9, or_ci(m, "self"), fp(p1))
    V <- vcov(m); b <- fixef(m)
    diff <- b["self"] - b["same_family"]; sed <- sqrt(V["self", "self"] + V["same_family", "same_family"] - 2 * V["self", "same_family"])
    r12 <- c(r12, rep(LBL[t], 6))
    c12 <- c(c12, "β_self odds ratio [95% CI]", "β_fam odds ratio [95% CI]", "β_self − β_fam, logit [95% CI]",
             "p (contrast)", "Marginal effect self (pp)", "Marginal effect family (pp)")
    v12 <- c(v12, or_ci(m, "self"), or_ci(m, "same_family"), logit_ci(diff, sed), fp(2 * pnorm(-abs(diff / sed))),
             sprintf("%+.1f", ame(m, d, "self")), sprintf("%+.1f", ame(m, d, "same_family")))
  }
  holm <- p.adjust(ps, method = "holm")
  equivalence <- list()
  for (t in names(LBL)) {
    rows9 <- c(rows9, LBL[t], LBL[t]); cols9 <- c(cols9, "Holm-adjusted p", "H1 supported (Y/N)")
    vals9 <- c(vals9, fp(holm[t]), ifelse(holm[t] < 0.05, "Y", "N"))
    if (holm[t] >= .05) {
      # The additive cell-model coefficient is a linear contrast. Compute it
      # on each complete paired instance, then apply the prespecified ±2 pp
      # TOST to its mean. This is not a test of the GLMM log-odds coefficient.
      delta <- D[task == t, .(delta=unname(coef(lm(success ~ self + same_family + writer + reader))["self"])), by=instance_id]$delta
      if (anyNA(delta) || length(delta) < 2) stop("Incomplete instance contrasts for TOST")
      est <- mean(delta); se <- sd(delta)/sqrt(length(delta)); df <- length(delta)-1
      if (se == 0) {
        p_lower <- as.numeric(est <= -.02); p_upper <- as.numeric(est >= .02)
      } else {
        p_lower <- pt((est + .02)/se, df, lower.tail=FALSE)
        p_upper <- pt((est - .02)/se, df, lower.tail=TRUE)
      }
      equivalence[[t]] <- data.table(task=t, n=length(delta), estimate_pp=100*est,
          ci90_low_pp=100*(est-qt(.95,df)*se), ci90_high_pp=100*(est+qt(.95,df)*se),
          lower_bound_pp=-2, upper_bound_pp=2, p_tost=max(p_lower,p_upper),
          equivalent=max(p_lower,p_upper)<.05, method="paired-instance t-TOST", primary_holm_p=holm[t])
    }
  }
  eq <- if (length(equivalence)) rbindlist(equivalence) else data.table(task=character(), p_tost=numeric(), equivalent=logical())
  fwrite(eq, file.path(RES,"E4","equivalence.csv"))
  # Supplemental dependence check; keep the prespecified instance-level
  # primary model above intact. ALF cuts share their original source episode.
  da <- copy(D[task == "alfworld"])
  da[, episode_id := factor(sub("-c[12]$", "", as.character(instance_id)))]
  if (uniqueN(da$episode_id) < uniqueN(da$instance_id)) {
    ms <- fit(success ~ self + same_family + writer + reader + (1|episode_id) + (1|instance_id), da)
    fwrite(data.table(task="alfworld", method="episode and cut random intercepts", beta_self=fixef(ms)["self"],
                     se_self=sqrt(diag(vcov(ms)))["self"], p_one_sided=pnorm(zstat(ms,"self"),lower.tail=FALSE)),
           file.path(RES,"E4","episode_sensitivity.csv"))
  }
  D[, task := factor(task)]
  mp <- fit(success ~ self + same_family + task * (writer + reader) + (1 | instance_id), D)
  rows9 <- c(rows9, "Pooled (task fixed effect)"); cols9 <- c(cols9, "β_self odds ratio [95% CI]"); vals9 <- c(vals9, or_ci(mp, "self"))
  b <- fixef(mp); V <- vcov(mp)
  diff <- b["self"] - b["same_family"]; sed <- sqrt(V["self", "self"] + V["same_family", "same_family"] - 2 * V["self", "same_family"])
  r12 <- c(r12, rep("Pooled", 6))
  c12 <- c(c12, "β_self odds ratio [95% CI]", "β_fam odds ratio [95% CI]", "β_self − β_fam, logit [95% CI]",
           "p (contrast)", "Marginal effect self (pp)", "Marginal effect family (pp)")
  v12 <- c(v12, or_ci(mp, "self"), or_ci(mp, "same_family"), logit_ci(diff, sed), fp(2 * pnorm(-abs(diff / sed))),
           sprintf("%+.1f", ame(mp, D, "self")), sprintf("%+.1f", ame(mp, D, "same_family")))
  write_cells("T09", rows9, cols9, vals9)
  write_cells("T12", r12, c12, v12)
  cat("T09 and T12 model cells written.\n")

  if (EXP == "E4") {
    # Supplemental crossed random-effects sensitivity for shared writers and readers within instances.
    crossed <- list()
    for (t in names(LBL)) {
      dc <- copy(D[as.character(task) == t])
      dc[, `:=`(
        iw = factor(paste(instance_id, writer, sep = ":")),
        ir = factor(paste(instance_id, reader, sep = ":"))
      )]
      mc <- fit(success ~ self + same_family + writer + reader + (1 | instance_id) + (1 | iw) + (1 | ir), dc)
      bc <- fixef(mc)["self"]
      sec <- sqrt(diag(vcov(mc)))["self"]
      zc <- bc / sec
      crossed[[t]] <- data.table(
        task = t,
        beta_self = unname(bc),
        se_self = unname(sec),
        or_ci = or_ci(mc, "self"),
        p_one_sided = unname(pnorm(zc, lower.tail = FALSE)),
        p_two_sided = unname(2 * pnorm(-abs(zc))),
        sd_instance = re_sd(mc, "instance_id"),
        sd_iw = re_sd(mc, "iw"),
        sd_ir = re_sd(mc, "ir")
      )
    }
    dir.create(file.path(RES, "E4"), showWarnings = FALSE, recursive = TRUE)
    fwrite(rbindlist(crossed), file.path(RES, "E4", "crossed_effects_sensitivity.csv"))
    cat("Crossed random-effects sensitivity written.\n")
  }
}

if (EXP == "E7") {
  D <- prep(primary_only(fread(file.path(RES, "E7", "glmm_input.csv"))[condition == "default"]))
  D[, lb := log2(budget_words)]
  r <- c(); cc <- c(); v <- c()
  for (t in names(LBL)) {
    d <- D[task == t]
    m <- fit(success ~ self * lb + same_family + writer + reader + (1 | instance_id), d)
    b <- fixef(m)["self:lb"]; se <- sqrt(diag(vcov(m)))["self:lb"]
    r <- c(r, LBL[t], LBL[t]); cc <- c(cc, "self × log2(budget), logit [95% CI]", "p (interaction)")
    v <- c(v, logit_ci(b, se), fp(2 * pnorm(-abs(b / se))))
  }
  write_cells("T13", r, cc, v)
  # T14: self x reader size (Medium only)
  dm <- D[budget == "medium"]; dm[, large := as.integer(reader_size == "large")]
  r <- c(); cc <- c(); v <- c()
  for (t in names(LBL)) {
    m <- fit(success ~ self + self:large + same_family + writer + reader + (1 | instance_id), dm[task == t])
    b <- fixef(m)["self:large"]; se <- sqrt(diag(vcov(m)))["self:large"]
    r <- c(r, "self × reader_size, logit [95% CI] (p)"); cc <- c(cc, sprintf("Δ_self(r) %s (pp)", LBL[t]))
    v <- c(v, sprintf("%s (p = %s)", logit_ci(b, se), fp(2 * pnorm(-abs(b / se)))))
  }
  write_cells("T14", r, cc, v)
  # T15: joint test of self x subgroup (LRT), Medium only
  first <- c(alfworld = "T1 ALF | Early cut (⅓)", musique = "T2 MSQ | 3-hop", longmemeval = "T3 LME | Information extraction")
  sub <- c(alfworld = "cut", musique = "hops", longmemeval = "group")
  r <- c(); cc <- c(); v <- c()
  for (t in names(LBL)) {
    d <- dm[task == t]; d[, sg := factor(get(sub[t]))]
    m0 <- fit(success ~ self + sg + same_family + writer + reader + (1 | instance_id), d)
    m1 <- fit(success ~ self * sg + same_family + writer + reader + (1 | instance_id), d)
    p <- lrt(m0, m1)
    r <- c(r, first[t]); cc <- c(cc, "p (interaction with subgroup)"); v <- c(v, fp(p))
  }
  write_cells("T15", r, cc, v)
  cat("T13, T14, T15 model cells written.\n")
}

if (EXP == "E9") {
  D <- prep(primary_only(fread(file.path(RES, "E9", "glmm_input.csv"))[!is.na(kfr) & !is.na(hall)]))
  r <- c(); cc <- c(); v <- c()
  naive_covariates <- list()
  for (t in names(LBL)) {
    d <- D[task == t]
    m0 <- fit(base_formula, d)
    m1 <- fit(success ~ self + same_family + kfr + hall + writer + reader + (1 | instance_id), d)
    b <- fixef(m1)
    se <- sqrt(diag(vcov(m1)))
    naive_covariates[[t]] <- data.table(naive_beta_kfr = unname(b["kfr"]), naive_se_kfr = unname(se["kfr"]),
                                       naive_beta_hall = unname(b["hall"]), naive_se_hall = unname(se["hall"]))
    r <- c(r, rep(LBL[t], 3)); cc <- c(cc, "β_self OR, no covariates", "β_self OR with KFR + HALL [95% CI]", "p")
    v <- c(v, sprintf("%.2f", exp(fixef(m0)["self"])), or_ci(m1, "self"), fp(pnorm(zstat(m1, "self"), lower.tail = FALSE)))
  }
  write_cells("T18", r, cc, v)
  cat("T18 model cells written.\n")

  # Supplemental summary-clustered sensitivity model accounting for 6 readers sharing each summary's kfr and hall.
  iw_sens <- list()
  for (t in names(LBL)) {
    di <- copy(D[task == t])
    di[, iw := factor(paste(instance_id, writer, sep = ":"))]
    m1_iw <- fit(success ~ self + same_family + kfr + hall + writer + reader + (1 | instance_id) + (1 | iw), di)
    bi <- fixef(m1_iw)["self"]
    sei <- sqrt(diag(vcov(m1_iw)))["self"]
    zi <- bi / sei
    iw_sens[[t]] <- cbind(data.table(
      task = t,
      n_rows = nrow(di),
      n_instances = uniqueN(di$instance_id),
      n_summaries = uniqueN(di$iw),
      beta_self = unname(bi),
      se_self = unname(sei),
      or_ci = or_ci(m1_iw, "self"),
      p_one_sided = unname(pnorm(zi, lower.tail = FALSE)),
      p_two_sided = unname(2 * pnorm(-abs(zi))),
      beta_kfr = unname(fixef(m1_iw)["kfr"]),
      se_kfr = unname(sqrt(diag(vcov(m1_iw)))["kfr"]),
      beta_hall = unname(fixef(m1_iw)["hall"]),
      se_hall = unname(sqrt(diag(vcov(m1_iw)))["hall"]),
      sd_instance = re_sd(m1_iw, "instance_id"),
      sd_iw = re_sd(m1_iw, "iw"),
      backend = if (inherits(m1_iw, "tmbwrap")) "glmmTMB" else "lme4"
    ), naive_covariates[[t]])
  }
  dir.create(file.path(RES, "E9"), showWarnings = FALSE, recursive = TRUE)
  fwrite(rbindlist(iw_sens), file.path(RES, "E9", "kfr_hall_iw_sensitivity.csv"))
  cat("E9 summary-clustered sensitivity written.\n")
}

if (EXP == "E11") {
  S <- fread(file.path(RES, "E11", "glmm_style.csv"))
  G <- primary_only(fread(file.path(RES, "E4", "glmm_input.csv"))[condition == "default" & budget == "medium"])
  D <- prep(merge(G, S[, !"success"], by = c("task", "instance_id", "writer", "reader")))
  D[, task := factor(task)]
  feats <- c("Words per sentence", "Bullet or header lines (%)", "Abbreviations per 100 words",
             "Undefined acronyms per 100 words", "Pronoun-to-noun ratio", "Numbers per 100 words", "Type–token ratio",
             "Key-value or JSON lines (%)")
  v <- c()
  for (i in seq_along(feats)) {
    D[, dz := as.numeric(scale(get(paste0("dist_f", i))))]
    m <- fit(success ~ self + same_family + dz + task * (writer + reader) + (1 | instance_id), D)
    b <- fixef(m)["dz"]; se <- sqrt(diag(vcov(m)))["dz"]
    v <- c(v, logit_ci(b, se))
  }
  write_cells("T21", rep("Writer–reader distance effect, logit per SD [95% CI]", length(feats)), feats, v)
  cat("T21 last row written.\n")
}

if (EXP == "E12") {
  D <- prep(primary_only(fread(file.path(RES, "E12", "mediation_input.csv"))))
  if (!"dist" %in% names(D)) stop("dist missing: run E11 --stage modernbert first, then E12 --stage score")
  r <- c(); cc <- c(); v <- c()
  for (t in names(LBL)) {
    d <- D[task == t]; d[, dz := as.numeric(scale(dist))]
    m1 <- fit(success ~ dz + writer + reader + (1 | instance_id), d)
    m2 <- fit(success ~ self + dz + writer + reader + (1 | instance_id), d)
    b <- fixef(m1)["dz"]; se <- sqrt(diag(vcov(m1)))["dz"]
    r <- c(r, rep(LBL[t], 3)); cc <- c(cc, "Style distance d(w, r), logit per SD [95% CI]", "p", "β_self OR after adding d(w, r) [95% CI]")
    v <- c(v, logit_ci(b, se), fp(2 * pnorm(-abs(b / se))), or_ci(m2, "self"))
  }
  write_cells("T23", r, cc, v)
  cat("T23 distance columns written.\n")
}

if (EXP == "E17") {
  D <- prep(primary_only(fread(file.path(RES, "E17", "glmm_input.csv"))))
  D[, you := as.integer(condition == "frame_self")]
  r <- c(); cc <- c(); v <- c()
  for (t in names(LBL)) {
    m <- fit(success ~ self * you + same_family + writer + reader + (1 | instance_id), D[task == t])
    b <- fixef(m)["self:you"]; se <- sqrt(diag(vcov(m)))["self:you"]
    r <- c(r, sprintf("%s | Self", LBL[t])); cc <- c(cc, "p (framing × true author)"); v <- c(v, fp(2 * pnorm(-abs(b / se))))
  }
  write_cells("T28", r, cc, v)
  cat("T28 p-values written.\n")
}
