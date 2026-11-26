# ==============================================================================
# Paired test of per-submap MSE: physical model with vs without lateral exchange
# + midday-only subset + direct pixel-matched 2D physical vs CNN (4.65 m) test
# ------------------------------------------------------------------------------
# Input : data/errors_per_submap.csv
#         (one row per model x offset x flight x submap x microhabitat)
#         data/per_submap_rmse_reanchored_self_anchored.csv (for 2D vs CNN row)
# Design: every submap is scored by both runs on the exact same 437,449 stride-
#         sampled bare-ground pixels in the CNN's 30% 50x50 m test blocks across
#         10 held-out test flights (50 open / 47 shaded submaps; 27 midday shaded).
# Model : MSE ~ lateral * microhabitat + (1 | flight) + (1 | submap_id),
#         Gamma GLMM with log link fitted with glmmTMB. The lateral effect is
#         reported as the MSE ratio with / without, per microhabitat.
#         Robustness: paired Wilcoxon and sign tests, uncentered (none) and
#         midday-only (eq2_open_midday) GLMMs, 8 non-calibration flights check,
#         and direct matched 2D-vs-CNN GLMM (N = 27 midday shaded submaps).
#         Residual diagnostics verified via DHARMa (500 unconditional simulations).
# Env   : INPUT_CSV, CNN_CSV, WITH_MODEL, WITHOUT_MODEL, OFFSET (default eq2_open), OUT_TAG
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

cand_cnn_csvs <- c(
  file.path(script_dir, "data/per_submap_rmse_reanchored_self_anchored.csv"),
  file.path(repo_root, "data/dnn_evaluation_outputs/per_submap_rmse_reanchored_self_anchored.csv")
)
default_cnn_csv <- cand_cnn_csvs[file.exists(cand_cnn_csvs)][1]

env_csv       <- Sys.getenv("INPUT_CSV", "")
input_csv     <- if (nzchar(env_csv)) env_csv else default_csv
env_cnn_csv   <- Sys.getenv("CNN_CSV", "")
cnn_csv       <- if (nzchar(env_cnn_csv)) env_cnn_csv else default_cnn_csv
with_model    <- Sys.getenv("WITH_MODEL",    "Physical, with lateral")
without_model <- Sys.getenv("WITHOUT_MODEL", "Physical, no lateral")
main_offset   <- Sys.getenv("OFFSET", "eq2_open")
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
# 1. Descriptives (including mean +/- SD and ME bias) and paired non-parametric tests
# ------------------------------------------------------------------------------
wide <- long %>%
  select(offset, flight, submap_id, daypart, microhabitat, lateral, MSE, ME) %>%
  pivot_wider(names_from = lateral, values_from = c(MSE, ME))

summarise_paired <- function(df_wide) {
  df_wide %>%
    summarise(n            = n(),
              mean_MSE_off = mean(MSE_off),
              sd_MSE_off   = sd(MSE_off),
              mean_MSE_on  = mean(MSE_on),
              sd_MSE_on    = sd(MSE_on),
              mean_ME_off  = mean(ME_off),
              sd_ME_off    = sd(ME_off),
              mean_ME_on   = mean(ME_on),
              sd_ME_on     = sd(ME_on),
              median_ratio = median(MSE_on / MSE_off),
              n_improved   = sum(MSE_on < MSE_off),
              wilcoxon_p   = wilcox.test(MSE_on, MSE_off, paired = TRUE, exact = FALSE)$p.value,
              sign_p       = binom.test(n_improved, n, p = 0.5)$p.value,
              .groups = "drop") %>%
    mutate(across(c(mean_MSE_off, sd_MSE_off, mean_MSE_on, sd_MSE_on,
                    mean_ME_off, sd_ME_off, mean_ME_on, sd_ME_on, median_ratio), ~ round(.x, 3)),
           across(c(wilcoxon_p, sign_p), ~ signif(.x, 3)))
}

np_all <- wide %>% group_by(offset, microhabitat) %>% summarise_paired()
np_mid <- wide %>%
  filter(offset == main_offset, daypart == "Noon") %>%
  mutate(offset = paste0(main_offset, "_midday")) %>%
  group_by(offset, microhabitat) %>%
  summarise_paired()
np_tests <- bind_rows(np_all, np_mid)

cat("\n=== Paired tests per offset x microhabitat (ratio < 1 = lateral helps) ===\n")
print(as.data.frame(np_tests), row.names = FALSE)

# Non-calibration 8 flights check (Discussion Section 4.4: excluding 23.9.19_1410 and 23.9.19_1510)
noncal_shade <- wide %>%
  filter(offset == main_offset, microhabitat == "shade",
         !(as.character(flight) %in% c("Zeelim_23.9.19_1410", "Zeelim_23.9.19_1510")))
cat(sprintf("\nNon-calibration 8 flights (shaded, %s): lowered in %d/%d submaps; mean MSE %.2f -> %.2f C^2\n",
            main_offset, sum(noncal_shade$MSE_on < noncal_shade$MSE_off), nrow(noncal_shade),
            mean(noncal_shade$MSE_off), mean(noncal_shade$MSE_on)))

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
# 3. Sensitivity to the offset convention + midday-only subset (Noon)
# ------------------------------------------------------------------------------
m_midday <- fit_glmm(long %>% filter(offset == main_offset, daypart == "Noon"))
midday_ratios <- cbind(offset = paste0(main_offset, "_midday"), ratio_on_off(m_midday))

sens <- bind_rows(
  lapply(offsets, function(o) cbind(offset = o, ratio_on_off(glmm_models[[o]]))),
  midday_ratios
)
cat("\n=== Sensitivity of the MSE ratio to the offset convention (incl. midday-only) ===\n")
print(sens, row.names = FALSE)
cat("\nMidday-only interaction (Wald chi-square):\n")
print(car::Anova(m_midday, type = 3)["lateral:microhabitat", ])

# ------------------------------------------------------------------------------
# 4. Direct Pixel-Matched Midday Shade Comparison: 2D Physical vs. CNN (4.65 m)
#    (Bottom row of Supplementary Table S5 and Main Text Section 3.3)
# ------------------------------------------------------------------------------
matched_df <- NULL
matched_glmm_summary <- NULL
m_cnn_vs_2d <- NULL
d_cnn_long <- NULL

if (!is.na(cnn_csv) && file.exists(cnn_csv)) {
  cnn_raw <- read.csv(cnn_csv, stringsAsFactors = FALSE)
  cnn_31 <- cnn_raw %>%
    filter(spatial_size == 31, !is.na(rmse_shade), n_shade > 0) %>%
    mutate(submap_id = as.character(submap),
           mse_shade = rmse_shade^2) %>%
    group_by(submap_id) %>%
    summarise(mse_cnn = mean(mse_shade), cnn_n = first(n_shade), .groups = "drop")

  phys_mid_shade <- raw %>%
    filter(offset == main_offset, microhabitat == "shade", daypart == "Noon",
           model %in% c(without_model, with_model)) %>%
    mutate(submap_id = paste(flight, submap, sep = "_"),
           tag = ifelse(model == without_model, "1d", "2d")) %>%
    select(flight, submap_id, n_shade = N, tag, MSE, ME) %>%
    pivot_wider(names_from = tag, values_from = c(MSE, ME), names_sep = "_") %>%
    rename(mse_1d = MSE_1d, mse_2d = MSE_2d, me_1d = ME_1d, me_2d = ME_2d)

  matched_df <- phys_mid_shade %>%
    inner_join(cnn_31, by = "submap_id") %>%
    arrange(submap_id)

  stopifnot(nrow(matched_df) == 27, all(matched_df$n_shade == matched_df$cnn_n))

  d_cnn_long <- matched_df %>%
    select(flight, submap_id, mse_2d, mse_cnn) %>%
    pivot_longer(cols = c(mse_2d, mse_cnn), names_to = "model_type", values_to = "MSE") %>%
    mutate(model_type = factor(ifelse(model_type == "mse_2d", "Physical_2D", "CNN_4.65m"),
                               levels = c("Physical_2D", "CNN_4.65m")),
           flight     = factor(flight),
           submap_id  = factor(submap_id))

  m_cnn_vs_2d <- glmmTMB(MSE ~ model_type + (1 | flight) + (1 | submap_id),
                         family = Gamma(link = "log"), data = d_cnn_long)
  em_c <- emmeans(m_cnn_vs_2d, ~ model_type, type = "response")
  ct_c <- contrast(em_c, method = "revpairwise")  # CNN_4.65m / Physical_2D
  ci_c <- as.data.frame(confint(ct_c))
  ts_c <- as.data.frame(test(ct_c))
  lo_c <- ci_c[[grep("LCL|lower", names(ci_c))[1]]]
  hi_c <- ci_c[[grep("UCL|upper", names(ci_c))[1]]]

  matched_glmm_summary <- data.frame(
    n_submaps      = nrow(matched_df),
    n_shaded_px    = sum(matched_df$n_shade),
    mean_MSE_1d    = round(mean(matched_df$mse_1d), 3),
    sd_MSE_1d      = round(sd(matched_df$mse_1d), 3),
    mean_MSE_2d    = round(mean(matched_df$mse_2d), 3),
    sd_MSE_2d      = round(sd(matched_df$mse_2d), 3),
    mean_MSE_cnn   = round(mean(matched_df$mse_cnn), 3),
    sd_MSE_cnn     = round(sd(matched_df$mse_cnn), 3),
    cnn_lower_n    = sum(matched_df$mse_cnn < matched_df$mse_2d),
    median_ratio   = round(median(matched_df$mse_cnn / matched_df$mse_2d), 3),
    glmm_ratio     = round(ci_c$ratio, 3),
    glmm_SE        = round(ci_c$SE, 3),
    lower_95CI     = round(lo_c, 3),
    upper_95CI     = round(hi_c, 3),
    z_ratio        = round(ts_c$z.ratio, 2),
    p_value        = signif(ts_c$p.value, 3),
    wilcoxon_p     = signif(wilcox.test(matched_df$mse_cnn, matched_df$mse_2d, paired = TRUE, exact = FALSE)$p.value, 3),
    stringsAsFactors = FALSE
  )

  cat("\n=== Direct Pixel-Matched Midday Shade Comparison: 2D Physical vs. CNN (4.65 m) ===\n")
  print(matched_glmm_summary, row.names = FALSE)
}

# ------------------------------------------------------------------------------
# 5. DHARMa residual diagnostics (unconditional simulation, 500 draws)
# ------------------------------------------------------------------------------
set.seed(42)
dharma_models <- c(glmm_models, setNames(list(m_midday), paste0(main_offset, "_midday")))
dharma_data   <- c(
  setNames(lapply(offsets, function(o) long %>% filter(offset == o)), offsets),
  setNames(list(long %>% filter(offset == main_offset, daypart == "Noon")), paste0(main_offset, "_midday"))
)
if (!is.null(m_cnn_vs_2d)) {
  dharma_models[["matched_2d_vs_cnn"]] <- m_cnn_vs_2d
  dharma_data[["matched_2d_vs_cnn"]]   <- d_cnn_long
}

dharma_lateral <- bind_rows(lapply(names(dharma_models), function(nm) {
  mod <- dharma_models[[nm]]
  d_sub <- dharma_data[[nm]]
  sim <- simulateResiduals(mod, n = 500, plot = FALSE)
  u <- testUniformity(sim, plot = FALSE)
  d <- testDispersion(sim, plot = FALSE)
  ot <- testOutliers(sim, plot = FALSE)
  data.frame(
    Analysis = "4. Physical Model Lateral Heat Exchange",
    Model = sprintf("Physical GLMM (%s)", nm),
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
# 6. Save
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
  if (!is.null(matched_df)) {
    write.csv(matched_df,           file.path(od, paste0("matched_2d_vs_cnn_27submaps", out_tag, ".csv")), row.names = FALSE)
    write.csv(matched_glmm_summary, file.path(od, paste0("matched_2d_vs_cnn_glmm",      out_tag, ".csv")), row.names = FALSE)
  }
}

if (!nzchar(out_tag)) {
  summary_path <- file.path(stat_res_dir, "dharma_diagnostics_summary.csv")
  existing_summary <- if (file.exists(summary_path)) read.csv(summary_path, stringsAsFactors = FALSE) %>% filter(Analysis != "4. Physical Model Lateral Heat Exchange") else data.frame()
  write.csv(bind_rows(existing_summary, dharma_lateral), summary_path, row.names = FALSE)
}

cat("\nSaved tables to", paste(out_dirs, collapse = " and "), "\n")
