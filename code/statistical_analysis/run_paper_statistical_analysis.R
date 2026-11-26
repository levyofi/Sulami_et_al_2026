# run_paper_statistical_analysis.R
# Core Primary Statistical Analysis (Diurnal GAMM) for Sulami et al. (ISPRS Revision)
# Uses SELF-ANCHORED test submap predictions (prediction and target each relative to submap open-sand baseline).
# Evaluates 9 spatial tile sizes (1x1 to 81x81) across open and shaded microhabitats across diurnal dayparts,
# performs AIC model selection across 8 repeated-measures candidate GAMMs (Table S2), generates Figure 4/5,
# and verifies model assumptions using unconditional DHARMa simulated residuals.

suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
  library(lubridate)
  library(stringr)
  library(mgcv)
  library(ggeffects)
  library(ggplot2)
  library(ggpubr)
  library(DHARMa)
})

cat("========================================================================================\n")
cat("SULAMI ET AL. PAPER STATISTICAL ANALYSIS (DIURNAL GAMM) — SELF-ANCHORED MSE\n")
cat("========================================================================================\n\n")

# 1. Base directories and file paths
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
cat(sprintf("Loading submap evaluation metrics from:\n  %s\n\n", csv_path))
df <- read.csv(csv_path, stringsAsFactors = FALSE)

# Filter for standard L1 unnormalized models
df_l1 <- df %>% filter(grepl("l1_50_50", checkpoint))

# Handle column naming differences:
# In per_submap_rmse_reanchored_self_anchored.csv: rmse_open / rmse_shade are self-anchored.
# In per_submap_rmse_reanchored.csv: rmse_anch_open / rmse_anch_shade are self-anchored.
if (!("rmse_anch_open" %in% names(df_l1)) && ("rmse_open" %in% names(df_l1))) {
  df_l1$rmse_anch_open <- df_l1$rmse_open
}
if (!("rmse_anch_shade" %in% names(df_l1)) && ("rmse_shade" %in% names(df_l1))) {
  df_l1$rmse_anch_shade <- df_l1$rmse_shade
}

# Average MSE directly across the 3 seeds per submap to yield independent submap observations
submap_avg <- df_l1 %>%
  group_by(spatial_size, flight, submap) %>%
  summarise(
    mse_open = mean(rmse_anch_open^2, na.rm = TRUE),
    mse_shade = if (all(is.na(rmse_anch_shade))) NA_real_ else mean(rmse_anch_shade^2, na.rm = TRUE),
    n_open = mean(n_open),
    n_shade = mean(n_shade),
    .groups = "drop"
  )

# Melt into long format: microhabitats 'open' and 'shade'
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
    factor_size = as.factor(spatial_size),
    microhabitat = as.factor(microhabitat)
  )

# 2. Add time of day and diurnal daypart
all_errors_hours <- all_errors %>%
  separate(flight, into = c("site", "date", "time"), sep = "_", remove = FALSE) %>%
  mutate(
    time4 = str_pad(as.character(time), width = 4, side = "left", pad = "0"),
    time_colon = str_replace(time4, "^([0-9]{2})([0-9]{2})$", "\\1:\\2"),
    dt_period = hm(time_colon),
    date_parsed = dmy(date),
    datetime = date_parsed + dt_period,
    datetime_hr = hour(round_date(datetime, unit = "hour")),
    time_class = case_when(
      datetime_hr %in% c(6, 7) ~ "morning",
      datetime_hr %in% c(17, 18) ~ "evening",
      datetime_hr >= 8 & datetime_hr <= 16 ~ "midday",
      TRUE ~ NA_character_
    )
  )

all_errors_hours$time_class <- factor(all_errors_hours$time_class, levels = c("morning", "midday", "evening"))
all_errors_hours$flight <- as.factor(all_errors_hours$flight)
all_errors_hours$microhabitat_time <- as.factor(paste(all_errors_hours$microhabitat, all_errors_hours$time_class))
all_errors_hours$submap_hab <- as.factor(paste(all_errors_hours$submap, all_errors_hours$microhabitat))

cat(sprintf("Prepared %d observations across %d test flights and 50 submaps.\n", nrow(all_errors_hours), length(unique(all_errors_hours$flight))))
print(table(all_errors_hours$time_class, all_errors_hours$microhabitat))

# 3. Fit Repeated-Measures Candidate GAMMs (8 Models with flight RE + per-submap factor-smooth bs="fs")
cat("\n--- Fitting Candidate Repeated-Measures GAMM Models (Gamma family with log link) ---\n")

m2  <- bam(MSE ~ s(model_size, k = 8, by = time_class) + s(flight, bs = "re") + s(model_size, submap_hab, bs = "fs", k = 5, m = 1), family = Gamma(link = log), data = all_errors_hours)
m3  <- bam(MSE ~ s(model_size, k = 8, by = time_class) + microhabitat + s(flight, bs = "re") + s(model_size, submap_hab, bs = "fs", k = 5, m = 1), family = Gamma(link = log), data = all_errors_hours)
m4  <- bam(MSE ~ s(model_size, k = 8, by = time_class) + microhabitat * time_class + s(flight, bs = "re") + s(model_size, submap_hab, bs = "fs", k = 5, m = 1), family = Gamma(link = log), data = all_errors_hours)
m5  <- bam(MSE ~ s(model_size, k = 8, by = time_class) + microhabitat + time_class + s(flight, bs = "re") + s(model_size, submap_hab, bs = "fs", k = 5, m = 1), family = Gamma(link = log), data = all_errors_hours)
m6  <- bam(MSE ~ s(model_size, k = 8, by = time_class) + s(model_size, k = 8, by = microhabitat) + microhabitat * time_class + s(flight, bs = "re") + s(model_size, submap_hab, bs = "fs", k = 5, m = 1), family = Gamma(link = log), data = all_errors_hours)
m8  <- bam(MSE ~ s(model_size, k = 8) + microhabitat * time_class + s(flight, bs = "re") + s(model_size, submap_hab, bs = "fs", k = 5, m = 1), family = Gamma(link = log), data = all_errors_hours)
m9  <- bam(MSE ~ model_size * microhabitat_time + s(flight, bs = "re") + s(model_size, submap_hab, bs = "fs", k = 5, m = 1), family = Gamma(link = log), data = all_errors_hours)
m10 <- bam(MSE ~ s(model_size, k = 8, by = microhabitat_time) + microhabitat_time + s(flight, bs = "re") + s(model_size, submap_hab, bs = "fs", k = 5, m = 1), family = Gamma(link = log), data = all_errors_hours)

# 4. AIC Model Selection
aic_table <- AIC(m10, m6, m3, m5, m4, m2, m8, m9)
aic_table$delta_AIC <- aic_table$AIC - min(aic_table$AIC)
aic_table$Model <- c(
  "1 (Selected): s(size, by = microhabitat * time) + microhabitat * time",
  "2: s(size, by = time) + s(size, by = microhabitat) + microhabitat * time",
  "3: s(size, by = time) + microhabitat",
  "4: s(size, by = time) + microhabitat + time",
  "5: s(size, by = time) + microhabitat * time",
  "6: s(size, by = time)",
  "7: s(size) + microhabitat * time",
  "8: tile width * microhabitat * time (linear, no smooth)"
)
aic_table <- aic_table %>% arrange(AIC)

cat("\n========================================================================================\n")
cat("AIC MODEL SELECTION TABLE (REPEATED-MEASURES CANDIDATE SET):\n")
cat("========================================================================================\n")
print(aic_table[, c("Model", "df", "AIC", "delta_AIC")])
cat("========================================================================================\n")

chosen_model <- m10  # Habitat-specific repeated-measures diurnal GAMM (lowest AIC)
cat("\n--- Model 10 (Paper Primary Specification) Summary ---\n")
print(summary(chosen_model))

# Parametric factor model version (microhabitat * time_class) for reporting interaction contrasts
m10_param <- bam(MSE ~ s(model_size, k = 8, by = microhabitat_time) + microhabitat * time_class + s(flight, bs = "re") + s(model_size, submap_hab, bs = "fs", k = 5, m = 1), family = Gamma(link = log), data = all_errors_hours)
cat("\n--- Model 10 Parametric Interaction Coefficients (microhabitat * time_class) ---\n")
print(summary(m10_param)$p.table)

# 5. Population-level Marginal Predictions (excluding random effects)
cat("\nComputing population-level marginal response curves with 95% CIs...\n")
predict_pop_gamm <- function(mod, sizes, mht_levels, df_ref) {
  grid <- expand.grid(
    model_size = sizes,
    microhabitat_time = mht_levels,
    stringsAsFactors = FALSE
  )
  grid$flight <- factor(levels(df_ref$flight)[1], levels = levels(df_ref$flight))
  grid$submap_hab <- factor(levels(df_ref$submap_hab)[1], levels = levels(df_ref$submap_hab))
  ex_re <- grep("flight|submap_hab", sapply(mod$smooth, function(s) s$label), value = TRUE)
  pr <- predict(mod, newdata = grid, type = "link", se.fit = TRUE, exclude = ex_re)
  grid %>%
    separate(microhabitat_time, into = c("microhabitat", "time_class"), sep = " ", remove = TRUE) %>%
    transmute(
      model_size = model_size,
      tile_width_m = model_size * 0.15,
      predicted = exp(pr$fit),
      std.error = exp(pr$fit) * pr$se.fit,
      conf.low = exp(pr$fit - 1.96 * pr$se.fit),
      conf.high = exp(pr$fit + 1.96 * pr$se.fit),
      microhabitat = factor(microhabitat, levels = c("open", "shade")),
      time_class = factor(time_class, levels = c("morning", "midday", "evening"))
    )
}

df_p <- predict_pop_gamm(chosen_model, c(1, 5, 9, 15, 21, 31, 47, 63, 81), levels(all_errors_hours$microhabitat_time), all_errors_hours)
df_p_smooth <- predict_pop_gamm(chosen_model, 1:81, levels(all_errors_hours$microhabitat_time), all_errors_hours)

cat("\nPredicted MSE and 95% Confidence Intervals (evaluated tile widths):\n")
print(df_p %>% arrange(time_class, microhabitat, model_size))

cat("\n--- 5b. Non-parametric Paired Submap & Flight Checks (Wilcoxon signed-rank vs 1 px) ---\n")
wide_sub <- all_errors_hours %>%
  select(flight, submap_hab, microhabitat, time_class, model_size, MSE) %>%
  pivot_wider(names_from = model_size, values_from = MSE, names_prefix = "s")
for (tc in levels(all_errors_hours$time_class)) {
  for (mh in levels(all_errors_hours$microhabitat)) {
    for (big in c(15, 31, 81)) {
      x <- wide_sub %>% filter(time_class == tc, microhabitat == mh)
      lr <- log(x[[paste0("s", big)]] / x$s1)
      cat(sprintf("%-8s %-5s %2d px vs 1 px: %2d of %2d lower; geom %+6.1f%%; Wilcoxon p = %.4g; by flight: %s\n",
                  tc, mh, big, sum(lr < 0), length(lr), 100 * (exp(mean(lr)) - 1),
                  suppressWarnings(wilcox.test(lr, exact = FALSE)$p.value),
                  paste(sprintf("%+.0f", 100 * (exp(tapply(lr, droplevels(x$flight), mean)) - 1)), collapse = " ")))
    }
  }
}
cat("\nObserved mean MSE for evening shade across evaluated widths:\n")
print(all_errors_hours %>% filter(time_class == "evening", microhabitat == "shade") %>%
        group_by(model_size) %>% summarise(mean_MSE = round(mean(MSE), 2), .groups = "drop"))

# 6. Generate Publication Figure 4 / 5
cat("\nGenerating Publication Figure (3 Facets: Morning, Midday, Evening; x-axis in meters)...\n")

time_labels <- c(
  "morning" = "(a) Morning (06:00-07:00)",
  "midday"  = "(b) Midday (08:00-16:00)",
  "evening" = "(c) Evening (17:00-18:00)"
)
df_p_smooth$time_label <- factor(time_labels[as.character(df_p_smooth$time_class)], levels = unname(time_labels))
all_errors_hours$time_label <- factor(time_labels[as.character(all_errors_hours$time_class)], levels = unname(time_labels))
all_errors_hours$tile_width_m <- all_errors_hours$model_size * 0.15

y_top <- ceiling(quantile(all_errors_hours$MSE, 0.98, na.rm = TRUE))

final_fig4 <- ggplot(df_p_smooth, aes(x = tile_width_m, y = predicted, color = microhabitat, group = microhabitat)) +
  geom_point(
    data = all_errors_hours,
    aes(x = tile_width_m, y = MSE, color = microhabitat),
    position = position_jitter(width = 0.15, height = 0, seed = 42),
    size = 1.8, alpha = 0.40
  ) +
  geom_ribbon(
    aes(ymin = conf.low, ymax = conf.high, fill = microhabitat),
    alpha = 0.22, color = NA, show.legend = FALSE
  ) +
  geom_line(linewidth = 1.1) +
  facet_wrap(~ time_label, nrow = 1) +
  scale_color_manual(values = c("open" = "#e66101", "shade" = "#0571b0"), labels = c("open" = "Open Sand", "shade" = "Shaded Ground")) +
  scale_fill_manual(values = c("open" = "#e66101", "shade" = "#0571b0")) +
  scale_x_continuous(breaks = c(0, 2, 4, 6, 8, 10, 12)) +
  coord_cartesian(ylim = c(0, y_top)) +
  labs(
    x = "Tile Width (m)",
    y = expression(bold("Mean Squared Error (MSE, " * degree * "C"^2 * ")")),
    color = "Microhabitat",
    fill = "Microhabitat"
  ) +
  theme_bw(base_size = 12) +
  theme(
    panel.grid.minor = element_blank(),
    panel.border = element_rect(color = "black", fill = NA, linewidth = 0.8),
    strip.background = element_rect(fill = "grey94", color = "black", linewidth = 0.8),
    strip.text = element_text(size = 11.5, face = "bold"),
    axis.title = element_text(size = 12.5, face = "bold"),
    legend.position = "top",
    legend.text = element_text(size = 11),
    legend.title = element_text(size = 11, face = "bold")
  )

# Output destinations
stat_res_dir <- file.path(script_dir, "results")
dir.create(stat_res_dir, showWarnings = FALSE, recursive = TRUE)
fig_out_dir <- file.path(repo_root, "figures")
dir.create(fig_out_dir, showWarnings = FALSE, recursive = TRUE)
fig_dirs <- unique(c(fig_out_dir, stat_res_dir))
for (d in fig_dirs) {
  ggsave(file.path(d, "Figure_4_diurnal_gamm_scaling_self_anchored.png"), final_fig4, dpi = 300, width = 11, height = 4.5, bg = "white")
}
cat("Saved updated Figure 5 (diurnal GAMM) plot.\n")

res_dirs <- unique(c(
  stat_res_dir,
  file.path(repo_root, "data/dnn_evaluation_outputs")
))
for (rd in res_dirs) {
  if (dir.exists(rd)) {
    write.csv(aic_table, file.path(rd, "gamm_aic_comparison_self_anchored.csv"), row.names = FALSE)
    write.csv(aic_table, file.path(rd, "gamm_aic_comparison.csv"), row.names = FALSE)
    write.csv(df_p, file.path(rd, "gamm_marginal_predictions_self_anchored.csv"), row.names = FALSE)
    write.csv(df_p, file.path(rd, "gamm_marginal_predictions.csv"), row.names = FALSE)
  }
}

# 6b. S4 Pixel-Count Sensitivity Check (Midday Shaded Ground)
cat("\n========================================================================================\n")
cat("SECTION 6b: S4 SHADED-PIXEL COUNT SENSITIVITY CHECK (MIDDAY)\n")
cat("========================================================================================\n")
midday_pix <- all_errors_hours %>% filter(time_class == "midday", spatial_size == 15)
n_midday_total <- sum(midday_pix$n)
n_midday_open <- sum(midday_pix$n[midday_pix$microhabitat == "open"])
n_midday_shade_df <- midday_pix %>% filter(microhabitat == "shade")
n_midday_shade <- sum(n_midday_shade_df$n)
n_lt50 <- sum(n_midday_shade_df$n < 50)
n_ge50 <- sum(n_midday_shade_df$n >= 50)
cat(sprintf("Midday target pixels: %d total (%d open, %d shaded across %d shaded submaps; range %d-%d, %d submaps < 50 px, %d submaps >= 50 px)\n",
            n_midday_total, n_midday_open, n_midday_shade, nrow(n_midday_shade_df),
            min(n_midday_shade_df$n), max(n_midday_shade_df$n), n_lt50, n_ge50))

d_ge50 <- droplevels(all_errors_hours %>% filter(!(microhabitat == "shade" & n < 50)))
m10_ge50 <- bam(MSE ~ s(model_size, k = 8, by = microhabitat_time) + microhabitat_time + s(flight, bs = "re") + s(model_size, submap_hab, bs = "fs", k = 5, m = 1),
                family = Gamma(link = "log"), data = d_ge50)
p_ge50 <- predict_pop_gamm(m10_ge50, c(1, 15, 31, 81), levels(d_ge50$microhabitat_time), d_ge50) %>%
  filter(microhabitat == "shade", time_class == "midday") %>% arrange(model_size)
cat(sprintf("Restricted GAMM (>= 50 shaded px, N = %d submaps): 1 px = %.2f -> 15 px (2.25 m) = %.2f (%+.1f%%) -> 31 px (4.65 m) = %.2f (%+.1f%%)\n",
            n_ge50, p_ge50$predicted[1], p_ge50$predicted[2], 100*(p_ge50$predicted[2]/p_ge50$predicted[1]-1),
            p_ge50$predicted[3], 100*(p_ge50$predicted[3]/p_ge50$predicted[1]-1)))

pooled_shade <- all_errors_hours %>%
  filter(time_class == "midday", microhabitat == "shade", spatial_size %in% c(1, 15, 31, 81)) %>%
  group_by(spatial_size) %>%
  summarise(weighted_mse = weighted.mean(MSE, n), .groups = "drop")
w1 <- pooled_shade$weighted_mse[pooled_shade$spatial_size == 1]
w15 <- pooled_shade$weighted_mse[pooled_shade$spatial_size == 15]
w31 <- pooled_shade$weighted_mse[pooled_shade$spatial_size == 31]
cat(sprintf("Pixel-weighted pooled midday shade MSE (8,273 pixels): 1 px = %.2f -> 15 px = %.2f (%+.1f%%) -> 31 px = %.2f (%+.1f%%)\n",
            w1, w15, 100*(w15/w1-1), w31, 100*(w31/w1-1)))

# 7. Unconditional DHARMa Simulated Residual Diagnostics (Selected Model 10)
cat("\n========================================================================================\n")
cat("SECTION 7: UNCONDITIONAL DHARMa RESIDUAL DIAGNOSTICS (MODEL 10)\n")
cat("========================================================================================\n")

simulate_dharma_bam_unconditional <- function(mod, data, analysis_name, model_label, nsim = 500, seed = 42) {
  set.seed(seed)
  sm_labels <- sapply(mod$smooth, function(s) s$label)
  ex_re <- grep("flight|submap_hab", sm_labels, value = TRUE)
  eta_fixed <- as.numeric(predict(mod, newdata = data, type = "link", exclude = ex_re))

  sm_fl <- mod$smooth[[which(sm_labels == "s(flight)")]]
  sm_fs <- mod$smooth[[which(sm_labels == "s(model_size,submap_hab)")]]
  X_all <- predict(mod, newdata = data, type = "lpmatrix")
  X_fs <- X_all[, sm_fs$first.para:sm_fs$last.para, drop = FALSE]

  sp_fl <- mod$sp[sm_fl$first.sp]
  sd_fl <- sqrt(mod$sig2 / sp_fl)

  sp_fs <- mod$sp[sm_fs$first.sp:sm_fs$last.sp]
  n_subs <- nlevels(data$submap_hab)
  k_fs <- ncol(X_fs) / n_subs
  P_fs <- matrix(0, ncol(X_fs), ncol(X_fs))
  for (j in seq_along(sm_fs$S)) {
    P_fs <- P_fs + (sp_fs[j] / mod$sig2) * sm_fs$S[[j]]
  }
  P_blk <- P_fs[1:k_fs, 1:k_fs]
  eig <- eigen(0.5 * (P_blk + t(P_blk)), symmetric = TRUE)
  L_cov <- eig$vectors %*% diag(1 / sqrt(pmax(eig$values, 1e-12)), k_fs)

  fl_idx <- as.integer(data$flight)
  n_flights <- nlevels(data$flight)
  n_obs <- nrow(data)
  alpha <- 1 / mod$sig2

  sim_matrix <- replicate(nsim, {
    b_fs <- as.vector(L_cov %*% matrix(rnorm(k_fs * n_subs), nrow = k_fs))
    re_draw <- rnorm(n_flights, mean = 0, sd = sd_fl)[fl_idx] + as.numeric(X_fs %*% b_fs)
    mu_draw <- exp(eta_fixed + re_draw)
    rgamma(n_obs, shape = alpha, scale = mu_draw / alpha)
  })

  sim_res <- createDHARMa(
    simulatedResponse = sim_matrix,
    observedResponse = data$MSE,
    fittedPredictedResponse = exp(eta_fixed),
    integerResponse = FALSE
  )
  u <- testUniformity(sim_res, plot = FALSE)
  d <- testDispersion(sim_res, plot = FALSE)
  o <- testOutliers(sim_res, plot = FALSE)

  data.frame(
    Analysis = analysis_name,
    Model = model_label,
    Package = "mgcv::bam",
    Simulation_Type = "unconditional (re-drawn flight + submap_hab bs=fs)",
    N = n_obs,
    KS_p = round(u$p.value, 4),
    Dispersion_ratio = round(unname(d$statistic), 3),
    Dispersion_p = round(d$p.value, 4),
    Outlier_p = round(o$p.value, 4),
    stringsAsFactors = FALSE
  )
}

dharma_diurnal <- simulate_dharma_bam_unconditional(
  chosen_model,
  all_errors_hours,
  analysis_name = "1. Diurnal GAMM",
  model_label = "M10: s(size, by = microhabitat * time_class) + microhabitat * time_class + s(flight, bs = 're') + s(size, submap_hab, bs = 'fs')"
)
print(dharma_diurnal, row.names = FALSE)

write.csv(dharma_diurnal, file.path(stat_res_dir, "dharma_diurnal_gamm.csv"), row.names = FALSE)
summary_path <- file.path(stat_res_dir, "dharma_diagnostics_summary.csv")
existing_summary <- if (file.exists(summary_path)) read.csv(summary_path, stringsAsFactors = FALSE) %>% filter(Analysis != "1. Diurnal GAMM") else data.frame()
write.csv(bind_rows(existing_summary, dharma_diurnal), summary_path, row.names = FALSE)

cat("\n=== DIURNAL GAMM STATISTICAL ANALYSIS COMPLETE ===\n")
