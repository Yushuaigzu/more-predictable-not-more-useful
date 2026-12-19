# Historical one-sided tests. Fixed panel, one random intercept per task instance.
suppressPackageStartupMessages(library(lme4))
options(contrasts = c("contr.sum", "contr.poly"), digits = 15)
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 2L)
panel <- read.csv(args[[1]], stringsAsFactors = FALSE)
tasks <- c("alfworld", "musique", "longmemeval")
stopifnot(all(table(panel$task)[tasks] == c(300, 400, 282) * 36),
          all(panel$success %in% c(0, 1)), !anyNA(panel))
family_id <- c(1, 1, 2, 2, 3, 4)
fit_task <- function(task_name) {
    d <- panel[panel$task == task_name, ]
    stopifnot(all(table(d$item, d$writer, d$reader) == 1L))
    d$self <- as.integer(d$writer == d$reader)
    d$related <- as.integer(!d$self & family_id[d$writer] == family_id[d$reader])
    d$item <- factor(d$item)
    d$writer <- factor(d$writer)
    d$reader <- factor(d$reader)
    fit <- glmer(success ~ self + related + writer + reader + (1 | item),
                 data = d, family = binomial,
                 control = glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5)))
    stopifnot(fit@optinfo$conv$opt == 0L, !length(fit@optinfo$conv$lme4$messages))
    beta <- unname(fixef(fit)["self"])
    se <- unname(sqrt(diag(vcov(fit)))["self"])
    data.frame(task = task_name, odds_ratio = exp(beta), low = exp(beta-1.96*se),
               high = exp(beta+1.96*se), p = pnorm(beta / se, lower.tail = FALSE))
}
results <- do.call(rbind, lapply(tasks, fit_task))
results$holm <- p.adjust(results$p, method = "holm")
write.csv(results, args[[2]], row.names = FALSE)
