# ==============================================================================
# Paired test of per-submap MSE: physical model with vs without lateral exchange
# ------------------------------------------------------------------------------
# Input : data/errors_per_submap.csv
#         (one row per model x offset x flight x submap x microhabitat).
# Design: every submap is scored by both runs on the same test blocks under the
#         same soil, roughness and forcing, so the comparison is paired. Submaps
#         are nested in flights (10 flights x <= 5 submaps), so flight and submap
#         are random intercepts.
# Model : MSE ~ lateral * microhabitat + (1 | flight) + (1 | submap_id),
#         Gamma GLMM with log link fitted with glmmTMB. The lateral effect is
#         reported as the MSE ratio with / without, per microhabitat.
#         Robustness: paired Wilcoxon and sign tests, and the GLMM refit under
#         every offset convention in the CSV (far_open = figure, none = raw).
#         Residual diagnostics verified via DHARMa (500 unconditional simulations).
# Env   : INPUT_CSV, WITH_MODEL, WITHOUT_MODEL, OFFSET (default far_open), OUT_TAG
# ==============================================================================

suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
  library(emmeans)
  suppressWarnings(library(glmmTMB))
  library(DHARMa)
})

# Locate script directory and repository root cleanly whether run via Rscript or sourced
get_script_dir <- function() {
  args <- commandArgs(trailingOnly = FALSE)
  file_arg <- grep("^--file=", args, value = TRUE)
  if (length(file_arg) > 0) {
    return(dirname(normalizePath(sub("^--file=", "", file_arg[1]))))
  }
  if (dir.exists("data") && file.exists("run_paper_statistical_analysis.R")) return(normalizePath(getwd()))
  if (dir.exists("code/statistical_analysis/data")) return(normalizePath("code/statistical_analysis"))
  normalizePath(getwd())
}
script_dir <- get_script_dir()
repo_root <- if (basename(script_dir) == "statistical_analysis") normalizePath(file.path(script_dir, "..", "..")) else normalizePath(getwd())

cand_csvs <- c(
  file.path(script_dir, "data/errors_per_submap.csv"),
  file.path(repo_root, "data/physical_model_outputs/errors_per_submap.csv")
)
default_csv <- cand_csvs[file.exists(cand_csvs)][1]
if (is.na(default_csv)) default_csv <- "data/errors_per_submap.csv"

env_csv       <- Sys.getenv("INPUT_CSV", "")
input_csv     <- if (nzchar(env_csv)) env_csv else default_csv
with_model    <- Sys.getenv("WITH_MODEL",    "Physical, with lateral")
without_model <- Sys.getenv("WITHOUT_MODEL", "Physical, no lateral")
main_offset   <- Sys.getenv("OFFSET", "far_open")
out_tag       <- Sys.getenv("OUT_TAG", "")

raw <- read.csv(input_csv, check.names = FALSE, stringsAsFactors = FALSE)
stopifnot(all(c(with_model, without_model) %in% raw$model))
cat("Input      :", input_csv, "\nLateral on :", with_model, "\nLateral off:", without_model, "\n")

long <- raw %>%
  filter(model %in% c(with_model, without_model), microhabitat %in% c("open", "shade")) %>%
  mutate(lateral      = factor(ifelse(model == with_model, "on", "off"), levels = c("off", "on")),
         microhabitat = factor(microhabitat, levels = c("open", "shade")),
         flight       = factor(flight),
         submap_id    = factor(paste(flight, submap, sep = "_"))) %>%
  group_by(offset, submap_id, microhabitat) %>% filter(n() == 2) %>% ungroup()

# ------------------------------------------------------------------------------
# 1. Descriptives and paired non-parametric tests
# ------------------------------------------------------------------------------
wide <- long %>%
  select(offset, flight, submap_id, daypart, microhabitat, lateral, MSE) %>%
  pivot_wider(names_from = lateral, values_from = MSE, names_prefix = "MSE_")

np_tests <- wide %>%
  group_by(offset, microhabitat) %>%
  summarise(n            = n(),
            mean_MSE_on  = mean(MSE_on),
            mean_MSE_off = mean(MSE_off),
            median_ratio = median(MSE_on / MSE_off),
            n_improved   = sum(MSE_on < MSE_off),
            wilcoxon_p   = wilcox.test(MSE_on, MSE_off, paired = TRUE, exact = FALSE)$p.value,
            sign_p       = binom.test(n_improved, n, p = 0.5)$p.value,
            .groups = "drop") %>%
  mutate(across(c(mean_MSE_on, mean_MSE_off, median_ratio), ~ round(.x, 3)),
         across(c(wilcoxon_p, sign_p), ~ signif(.x, 3)))

cat("\n=== Paired tests per offset x microhabitat (ratio < 1 = lateral helps) ===\n")
print(as.data.frame(np_tests), row.names = FALSE)

# ------------------------------------------------------------------------------
# 2. Gamma-log GLMM on MSE
# ------------------------------------------------------------------------------
fit_glmm <- function(d) {
  glmmTMB(MSE ~ lateral * microhabitat + (1 | flight) + (1 | submap_id),
          family = Gamma(link = "log"), data = d)
}
ratio_on_off <- function(m) {
  em <- emmeans(m, ~ lateral | microhabitat, type = "response")
  ct <- contrast(em, method = "revpairwise")                    # on / off
  ci <- as.data.frame(confint(ct)); pv <- as.data.frame(test(ct))$p.value
  lo <- ci[[grep("LCL|lower", names(ci))[1]]]; hi <- ci[[grep("UCL|upper", names(ci))[1]]]
  data.frame(microhabitat = ci$microhabitat, MSE_ratio = round(ci$ratio, 3),
             lower = round(lo, 3), upper = round(hi, 3), p = signif(pv, 3))
}

offsets <- unique(long$offset)
glmm_models <- setNames(lapply(offsets, function(o) fit_glmm(long %>% filter(offset == o))), offsets)
m_main <- glmm_models[[main_offset]]

cat("\n=== Gamma-log GLMM on MSE, offset =", main_offset, "===\n")
print(summary(m_main)$coefficients$cond)
vc <- VarCorr(m_main)$cond
cat("\nRandom-effect SDs:\n")
print(data.frame(group = names(vc), sd = round(sapply(vc, function(v) attr(v, "stddev")), 3)), row.names = FALSE)

main_ratios <- ratio_on_off(m_main)
cat("\nMSE ratio (with / without lateral) with 95% CI, per microhabitat:\n")
print(main_ratios, row.names = FALSE)

cat("\nDoes the lateral effect differ between open and shade? (interaction, Wald chi-square)\n")
print(car::Anova(m_main, type = 3)["lateral:microhabitat", ])

# ------------------------------------------------------------------------------
# 3. Sensitivity to the offset convention
# ------------------------------------------------------------------------------
sens <- bind_rows(lapply(offsets, function(o) {
  cbind(offset = o, ratio_on_off(glmm_models[[o]]))
}))
cat("\n=== Sensitivity of the MSE ratio to the offset convention ===\n")
print(sens, row.names = FALSE)

# ------------------------------------------------------------------------------
# 4. DHARMa residual diagnostics (unconditional simulation, 500 draws)
# ------------------------------------------------------------------------------
set.seed(42)
dharma_lateral <- bind_rows(lapply(offsets, function(o) {
  mod <- glmm_models[[o]]
  d_sub <- long %>% filter(offset == o)
  sim <- simulateResiduals(mod, n = 500, plot = FALSE)
  u <- testUniformity(sim, plot = FALSE)
  d <- testDispersion(sim, plot = FALSE)
  ot <- testOutliers(sim, plot = FALSE)
  data.frame(
    Analysis = "4. Physical Model Lateral Heat Exchange",
    Model = sprintf("Physical GLMM (offset = %s)", o),
    Package = "glmmTMB",
    Simulation_Type = "unconditional (default re.form = NULL)",
    N = nrow(d_sub),
    KS_p = round(u$p.value, 4),
    Dispersion_ratio = round(unname(d$statistic), 3),
    Dispersion_p = round(d$p.value, 4),
    Outlier_p = round(ot$p.value, 4),
    stringsAsFactors = FALSE
  )
}))
cat("\n=== DHARMa Residual Diagnostics (Physical Model GLMMs) ===\n")
print(dharma_lateral, row.names = FALSE)

# ------------------------------------------------------------------------------
# 5. Save
# ------------------------------------------------------------------------------
stat_res_dir <- file.path(script_dir, "results")
dir.create(stat_res_dir, showWarnings = FALSE, recursive = TRUE)
out_dirs <- unique(c(stat_res_dir, file.path(repo_root, "data/physical_model_outputs")))
for (od_mk in out_dirs) dir.create(od_mk, showWarnings = FALSE, recursive = TRUE)

for (od in out_dirs) {
  write.csv(np_tests,       file.path(od, paste0("lateral_on_off_nonparametric_tests", out_tag, ".csv")), row.names = FALSE)
  write.csv(main_ratios,    file.path(od, paste0("lateral_on_off_glmm_mse_ratios",     out_tag, ".csv")), row.names = FALSE)
  write.csv(sens,           file.path(od, paste0("lateral_on_off_offset_sensitivity",  out_tag, ".csv")), row.names = FALSE)
  write.csv(dharma_lateral, file.path(od, paste0("dharma_lateral_glmms",               out_tag, ".csv")), row.names = FALSE)
}

if (!nzchar(out_tag)) {
  summary_path <- file.path(stat_res_dir, "dharma_diagnostics_summary.csv")
  existing_summary <- if (file.exists(summary_path)) read.csv(summary_path, stringsAsFactors = FALSE) %>% filter(Analysis != "4. Physical Model Lateral Heat Exchange") else data.frame()
  write.csv(bind_rows(existing_summary, dharma_lateral), summary_path, row.names = FALSE)
}

cat("\nSaved tables to", paste(out_dirs, collapse = " and "), "\n")
