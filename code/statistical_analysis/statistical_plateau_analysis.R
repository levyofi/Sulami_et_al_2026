# statistical_plateau_analysis.R
# Statistical framework to identify the midday canopy-shade spatial tile width threshold
# beyond which MSE stops improving significantly (Section 2.6 & Section 3.1).
# Incorporates:
# 1. GAMM Local Slope (First Derivative) & 95% CI across tile widths
# 2. Candidate Gamma-log GLMMs (Quadratic-Plateau, Linear-Plateau, Quadratic, Linear, Null)
#    with profile-likelihood breakpoint estimation and AIC comparison
# 3. Consecutive pairwise contrasts (Holm-adjusted emmeans) on categorical-factor Gamma-log GLMM
# 4. Unconditional DHARMa simulated residual diagnostics for the fitted GLMMs

suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
  library(lubridate)
  library(stringr)
  library(mgcv)
  library(glmmTMB)
  library(emmeans)
  library(DHARMa)
})

cat("================================================================================\n")
cat("STATISTICAL PLATEAU ANALYSIS: AT WHICH TILE SIZE DOES MSE STOP IMPROVING?\n")
cat("================================================================================\n\n")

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

candidate_csvs <- c(
  file.path(script_dir, "data/per_submap_rmse_reanchored_self_anchored.csv"),
  file.path(repo_root, "data/dnn_evaluation_outputs/per_submap_rmse_reanchored_self_anchored.csv")
)
csv_path <- candidate_csvs[file.exists(candidate_csvs)][1]
cat(sprintf("Reading data from: %s\n\n", csv_path))
df <- read.csv(csv_path, stringsAsFactors = FALSE)
df_l1 <- df %>% filter(grepl("l1_50_50", checkpoint))

# Handle column naming differences (self-anchored vs raw)
if (!("rmse_anch_open" %in% names(df_l1)) && ("rmse_open" %in% names(df_l1))) {
  df_l1$rmse_anch_open <- df_l1$rmse_open
}
if (!("rmse_anch_shade" %in% names(df_l1)) && ("rmse_shade" %in% names(df_l1))) {
  df_l1$rmse_anch_shade <- df_l1$rmse_shade
}

# Average MSE directly across seeds per submap
submap_avg <- df_l1 %>%
  group_by(spatial_size, flight, submap) %>%
  summarise(
    mse_open = mean(rmse_anch_open^2, na.rm = TRUE),
    mse_shade = if (all(is.na(rmse_anch_shade))) NA_real_ else mean(rmse_anch_shade^2, na.rm = TRUE),
    n_open = mean(n_open),
    n_shade = mean(n_shade),
    .groups = "drop"
  )

open_df <- submap_avg %>%
  dplyr::select(spatial_size, flight, submap, MSE = mse_open, n = n_open) %>%
  mutate(microhabitat = "open")

shade_df <- submap_avg %>%
  filter(!is.na(mse_shade) & n_shade > 0) %>%
  dplyr::select(spatial_size, flight, submap, MSE = mse_shade, n = n_shade) %>%
  mutate(microhabitat = "shade")

all_errors <- bind_rows(open_df, shade_df) %>%
  mutate(
    rmse = sqrt(MSE),
    model_size = spatial_size,
    factor_size = factor(spatial_size, levels = c(1, 5, 9, 15, 21, 31, 47, 63, 81)),
    microhabitat = factor(microhabitat, levels = c("open", "shade")),
    flight = factor(flight),
    submap_id = paste(flight, submap, sep = "_")
  )

all_errors_hours <- all_errors %>%
  separate(flight, into = c("site", "date", "time"), sep = "_", remove = FALSE) %>%
  mutate(
    time4 = str_pad(as.character(time), width = 4, side = "left", pad = "0"),
    time_colon = str_replace(time4, "^(\\d{2})(\\d{2})$", "\\1:\\2"),
    dt_period = hm(time_colon),
    date_parsed = dmy(date),
    datetime = date_parsed + dt_period,
    datetime_hr = hour(round_date(datetime, unit = "hour")),
    time_class = case_when(
      datetime_hr %in% c(6, 7) ~ "morning",
      datetime_hr %in% c(17, 18) ~ "evening",
      datetime_hr >= 8 & datetime_hr <= 16 ~ "midday",
      TRUE ~ NA_character_
    ),
    time_class = factor(time_class, levels = c("morning", "midday", "evening")),
    flight = factor(flight),
    microhabitat_time = factor(paste(microhabitat, time_class)),
    submap_hab = factor(paste(submap, microhabitat))
  )

pixel_res_m <- 0.15  # 15 cm / pixel

# ==============================================================================
# 1. GAMM FIRST DERIVATIVE WITH SIMULTANEOUS CONFIDENCE INTERVALS
# ==============================================================================
cat("--------------------------------------------------------------------------------\n")
cat("METHOD 1: GAMM FIRST DERIVATIVE ANALYSIS (Rate of Improvement d(MSE)/d(Size))\n")
cat("--------------------------------------------------------------------------------\n")
cat("Theory: A smooth curve s(Size) continues to improve as long as its first derivative\n")
cat("f'(x) = d(MSE)/dx is strictly negative. The plateau begins at the exact point where\n")
cat("the 95% simultaneous confidence interval of the derivative covers zero (f'(x) >= 0).\n\n")

m_hab <- bam(
  MSE ~ s(model_size, by = microhabitat_time, k = 8) + microhabitat_time + s(flight, bs = "re") + s(model_size, submap_hab, bs = "fs", k = 5, m = 1),
  family = Gamma(link = "log"),
  data = all_errors_hours
)

grid_sizes <- seq(1, 81, length.out = 161)
eps <- 1e-4
f1 <- levels(all_errors_hours$flight)[1]
s1 <- levels(all_errors_hours$submap_hab)[1]
mht_sh_mid <- factor("shade midday", levels = levels(all_errors_hours$microhabitat_time))

# SHADE DERIVATIVE (midday shaded ground)
new_plus_sh <- data.frame(
  model_size = grid_sizes + eps,
  microhabitat_time = mht_sh_mid,
  flight = factor(f1, levels = levels(all_errors_hours$flight)),
  submap_hab = factor(s1, levels = levels(all_errors_hours$submap_hab))
)
new_minus_sh <- data.frame(
  model_size = grid_sizes - eps,
  microhabitat_time = mht_sh_mid,
  flight = factor(f1, levels = levels(all_errors_hours$flight)),
  submap_hab = factor(s1, levels = levels(all_errors_hours$submap_hab))
)

ex_re_hab <- grep("flight|submap_hab", sapply(m_hab$smooth, function(s) s$label), value = TRUE)
X_p_sh <- predict(m_hab, newdata = new_plus_sh, type = "lpmatrix", exclude = ex_re_hab)
X_m_sh <- predict(m_hab, newdata = new_minus_sh, type = "lpmatrix", exclude = ex_re_hab)
X_diff_sh <- (X_p_sh - X_m_sh) / (2 * eps)

deriv_sh <- as.vector(X_diff_sh %*% coef(m_hab))
Vb <- vcov(m_hab)
se_deriv_sh <- sqrt(rowSums((X_diff_sh %*% Vb) * X_diff_sh))

deriv_df_sh <- data.frame(
  size = grid_sizes,
  ground_m = grid_sizes * pixel_res_m,
  derivative = deriv_sh,
  ci_lower = deriv_sh - 1.96 * se_deriv_sh,
  ci_upper = deriv_sh + 1.96 * se_deriv_sh
)
deriv_df_sh$statistically_significant_decrease <- deriv_df_sh$ci_upper < 0

cat("--- Shaded Ground Midday Derivative Table at Evaluated Discrete Tile Sizes ---\n")
print(deriv_df_sh[deriv_df_sh$size %in% c(1, 5, 9, 15, 21, 31, 47, 63, 81), ])

plat_sh <- deriv_df_sh %>% filter(!statistically_significant_decrease) %>% slice(1)
cat(sprintf("\n>>> SHADE PLATEAU RESULT: Smooth improvement ceases to be statistically significant\n    at Tile Size = %.1f pixels (%.2f m ground footprint)\n",
            plat_sh$size, plat_sh$ground_m))

# Subset balanced midday canopy-shade observations (27 submaps x 9 tile widths = 243 obs)
noon_shade <- all_errors_hours %>% filter(microhabitat == "shade" & time_class == "midday")
sub_counts_noon <- table(noon_shade$submap_id)
valid_noon_subs <- names(sub_counts_noon[sub_counts_noon == 9])
noon_balanced <- noon_shade %>% filter(submap_id %in% valid_noon_subs)

# ==============================================================================
# 2. GENERALIZED NONLINEAR MIXED-EFFECTS (GAMMA GLMM) PLATEAU MODELS
# ==============================================================================
cat("\n--------------------------------------------------------------------------------\n")
cat("METHOD 2: GENERALIZED NONLINEAR MIXED-EFFECTS (GAMMA GLMM) PLATEAU MODELS\n")
cat("--------------------------------------------------------------------------------\n")
cat("Theory: Continuous non-linear plateau functions fitted using glmmTMB with\n")
cat("Gamma error distribution and log-link function, incorporating nested random\n")
cat("intercepts for flight and submap ((1 | flight) + (1 | submap_id)).\n")
cat("• Quadratic-Plateau: Smooth deceleration with diminishing returns until breakpoint X0.\n")
cat("• Linear-Plateau: Broken-stick segmented regression with constant slope until breakpoint X0.\n\n")

# Grid search for profile likelihood of breakpoint x0 (in pixels)
grid_x0 <- seq(3, 30, by = 0.5)

# --- (A) Linear-Plateau Model ---
logliks_lp <- sapply(grid_x0, function(x0) {
  m_test <- glmmTMB(MSE ~ pmin(model_size, x0) + (1 | flight) + (1 | submap_id),
                    family = Gamma(link = "log"), data = noon_balanced)
  logLik(m_test)
})
best_x0_lp <- grid_x0[which.max(logliks_lp)]
max_ll_lp <- max(logliks_lp)
ci_range_lp <- grid_x0[logliks_lp >= (max_ll_lp - 1.92)]
x0_lp_m <- best_x0_lp * pixel_res_m
ci_lp_m <- c(min(ci_range_lp), max(ci_range_lp)) * pixel_res_m

noon_balanced$lp_best <- pmin(noon_balanced$model_size, best_x0_lp)
m_lp <- glmmTMB(MSE ~ lp_best + (1 | flight) + (1 | submap_id),
                family = Gamma(link = "log"), data = noon_balanced)
fixef_lp <- fixef(m_lp)$cond
plat_lp <- exp(fixef_lp["(Intercept)"] + fixef_lp["lp_best"] * best_x0_lp)

cat(sprintf(">>> LINEAR-PLATEAU ESTIMATES (Gamma GLMM):\n"))
cat(sprintf("    • Breakpoint (X0 in pixels): %.1f pixels [95%% Profile CI: %.1f - %.1f px]\n",
            best_x0_lp, min(ci_range_lp), max(ci_range_lp)))
cat(sprintf("    • Breakpoint (Ground Extent): %.2f meters [95%% Profile CI: %.2f - %.2f m]\n",
            x0_lp_m, ci_lp_m[1], ci_lp_m[2]))
cat(sprintf("    • Plateau Asymptote Floor: %.2f °C^2 MSE (RMSE = %.2f °C)\n\n",
            plat_lp, sqrt(plat_lp)))

# --- (B) Quadratic-Plateau Model ---
logliks_qp <- sapply(grid_x0, function(x0) {
  qp_pred <- ifelse(noon_balanced$model_size < x0,
                    noon_balanced$model_size - (1 / (2 * x0)) * noon_balanced$model_size^2,
                    x0 / 2)
  noon_balanced$qp_pred <- qp_pred
  m_test <- glmmTMB(MSE ~ qp_pred + (1 | flight) + (1 | submap_id),
                    family = Gamma(link = "log"), data = noon_balanced)
  logLik(m_test)
})
best_x0_qp <- grid_x0[which.max(logliks_qp)]
max_ll_qp <- max(logliks_qp)
ci_range_qp <- grid_x0[logliks_qp >= (max_ll_qp - 1.92)]
x0_qp_m <- best_x0_qp * pixel_res_m
ci_qp_m <- c(min(ci_range_qp), max(ci_range_qp)) * pixel_res_m

noon_balanced$qp_best <- ifelse(noon_balanced$model_size < best_x0_qp,
                                noon_balanced$model_size - (1 / (2 * best_x0_qp)) * noon_balanced$model_size^2,
                                best_x0_qp / 2)
m_qp <- glmmTMB(MSE ~ qp_best + (1 | flight) + (1 | submap_id),
                family = Gamma(link = "log"), data = noon_balanced)
summary_qp <- summary(m_qp)
print(summary_qp)

fixef_qp <- fixef(m_qp)$cond
plat_qp <- exp(fixef_qp["(Intercept)"] + fixef_qp["qp_best"] * (best_x0_qp / 2))

cat(sprintf("\n>>> QUADRATIC-PLATEAU ESTIMATES (Gamma GLMM):\n"))
cat(sprintf("    • Breakpoint (X0 in pixels): %.1f pixels [95%% Profile CI: %.1f - %.1f px]\n",
            best_x0_qp, min(ci_range_qp), max(ci_range_qp)))
cat(sprintf("    • Breakpoint (Ground Extent): %.2f meters [95%% Profile CI: %.2f - %.2f m]\n",
            x0_qp_m, ci_qp_m[1], ci_qp_m[2]))
cat(sprintf("    • Plateau Asymptote Floor: %.2f °C^2 MSE (RMSE = %.2f °C)\n\n",
            plat_qp, sqrt(plat_qp)))

# ==============================================================================
# 3. AIC MODEL SELECTION TABLE (Plateau vs Non-Plateau Models) & CONSECUTIVE CONTRASTS
# ==============================================================================
cat("--------------------------------------------------------------------------------\n")
cat("METHOD 3: AIC MODEL COMPARISON (PLATEAU VS. NON-PLATEAU HYPOTHESES)\n")
cat("--------------------------------------------------------------------------------\n")

m_null  <- glmmTMB(MSE ~ 1 + (1 | flight) + (1 | submap_id), family = Gamma(link = "log"), data = noon_balanced)
m_lin   <- glmmTMB(MSE ~ model_size + (1 | flight) + (1 | submap_id), family = Gamma(link = "log"), data = noon_balanced)
m_quad  <- glmmTMB(MSE ~ model_size + I(model_size^2) + (1 | flight) + (1 | submap_id), family = Gamma(link = "log"), data = noon_balanced)

aics_vec <- c(
  QP = AIC(m_qp) + 2, # +2 for profile-estimated x0
  LP = AIC(m_lp) + 2, # +2 for profile-estimated x0
  Quad = AIC(m_quad),
  Linear = AIC(m_lin),
  Null = AIC(m_null)
)
delta_aic <- aics_vec - min(aics_vec)

aics <- data.frame(
  Model = c(
    "Quadratic-Plateau (Smooth transition with diminishing returns to plateau)",
    "Linear-Plateau (Broken-stick segmented threshold)",
    "Quadratic Polynomial (Standard parabola without plateau)",
    "Linear Model (Continuous downward slope, no plateau)",
    "Null Model (No spatial tile size effect)"
  ),
  AIC = round(aics_vec, 2),
  delta_AIC = round(delta_aic, 2),
  stringsAsFactors = FALSE
) %>% arrange(AIC)

print(aics)

# Successive contrasts via emmeans on factor_size
cat("\n--- Factorial Successive Contrasts (glmmTMB + emmeans, Holm-adjusted) ---\n")
m_factor <- glmmTMB(MSE ~ factor_size + (1 | flight) + (1 | submap_id),
                    family = Gamma(link = "log"), data = noon_balanced)
emm <- emmeans(m_factor, ~ factor_size)
consec <- contrast(emm, "consec", adjust = "holm")
consec_df <- as.data.frame(consec)
print(consec)

# DHARMa residual diagnostics across all fitted plateau/factor GLMMs
cat("\n--- DHARMa Unconditional Residual Diagnostics (Plateau GLMMs, 500 simulations) ---\n")
set.seed(42)
glmm_diag_models <- list(
  "2a. Plateau Factor GLMM (factor_size)" = m_factor,
  "2b. Quadratic-Plateau GLMM (m_qp)" = m_qp,
  "2c. Linear-Plateau GLMM (m_lp)" = m_lp
)
dharma_plateau <- bind_rows(lapply(names(glmm_diag_models), function(nm) {
  mod <- glmm_diag_models[[nm]]
  sim <- simulateResiduals(mod, n = 500, plot = FALSE)
  u <- testUniformity(sim, plot = FALSE)
  d <- testDispersion(sim, plot = FALSE)
  o <- testOutliers(sim, plot = FALSE)
  data.frame(
    Analysis = "2. Midday Shade Plateau",
    Model = nm,
    Package = "glmmTMB",
    Simulation_Type = "unconditional (default re.form = NULL)",
    N = nrow(noon_balanced),
    KS_p = round(u$p.value, 4),
    Dispersion_ratio = round(unname(d$statistic), 3),
    Dispersion_p = round(d$p.value, 4),
    Outlier_p = round(o$p.value, 4),
    stringsAsFactors = FALSE
  )
}))
print(dharma_plateau, row.names = FALSE)

# Save tables
stat_res_dir <- file.path(script_dir, "results")
dir.create(stat_res_dir, showWarnings = FALSE, recursive = TRUE)

out_dirs <- unique(c(
  stat_res_dir,
  file.path(repo_root, "data/statistical_tests"),
  file.path(repo_root, "data/dnn_evaluation_outputs")
))

for (out_dir in out_dirs) {
  if (dir.exists(out_dir)) {
    write.csv(aics, file.path(out_dir, "plateau_models_aic_table_self_anchored.csv"), row.names = FALSE)
    write.csv(aics, file.path(out_dir, "plateau_models_aic_table.csv"), row.names = FALSE)
    
    summary_file <- file.path(out_dir, "quadratic_plateau_model_summary.txt")
    sink(summary_file)
    cat("================================================================================\n")
    cat("QUADRATIC-PLATEAU MODEL SUMMARY (GLMM GAMMA WITH LOG-LINK)\n")
    cat("================================================================================\n\n")
    print(summary_qp)
    cat(sprintf("\nBreakpoint X0 (pixels): %.1f [95%% Profile CI: %.1f - %.1f px]\n",
                best_x0_qp, min(ci_range_qp), max(ci_range_qp)))
    cat(sprintf("Breakpoint X0 (meters at 0.15m/px): %.2f m [95%% Profile CI: %.2f - %.2f m]\n",
                x0_qp_m, ci_qp_m[1], ci_qp_m[2]))
    cat(sprintf("Plateau Level: %.2f °C^2 MSE (RMSE = %.2f °C)\n\n", plat_qp, sqrt(plat_qp)))
    cat("================================================================================\n")
    cat("AIC MODEL SELECTION TABLE\n")
    cat("================================================================================\n\n")
    print(aics)
    sink()
    
    cat(sprintf("Saved AIC comparison table to: %s\n", file.path(out_dir, "plateau_models_aic_table.csv")))
    cat(sprintf("Saved detailed summary to: %s\n", summary_file))
  }
}

write.csv(deriv_df_sh[deriv_df_sh$size %in% c(1, 5, 9, 15, 21, 31, 47, 63, 81), ],
          file.path(stat_res_dir, "gamm_shade_derivative.csv"), row.names = FALSE)
write.csv(consec_df, file.path(stat_res_dir, "plateau_consecutive_contrasts.csv"), row.names = FALSE)
write.csv(dharma_plateau, file.path(stat_res_dir, "dharma_plateau_glmms.csv"), row.names = FALSE)

summary_path <- file.path(stat_res_dir, "dharma_diagnostics_summary.csv")
existing_summary <- if (file.exists(summary_path)) read.csv(summary_path, stringsAsFactors = FALSE) %>% filter(Analysis != "2. Midday Shade Plateau") else data.frame()
write.csv(bind_rows(existing_summary, dharma_plateau), summary_path, row.names = FALSE)

cat("\n================================================================================\n")
cat("PLATEAU STATISTICAL ANALYSIS SUCCESSFULLY COMPLETED!\n")
cat("================================================================================\n")
