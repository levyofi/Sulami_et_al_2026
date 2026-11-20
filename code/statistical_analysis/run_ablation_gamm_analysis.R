# ==============================================================================
# Final Model Ablation Statistical Analysis: Pairwise GAMMs & Empirical Margins
# ------------------------------------------------------------------------------
# Analyzes the FullResDilatedCNN (with FiLM) ablation experiment from final_model.
# Uses test submap evaluations across all 9 spatial tile sizes (averaged over 3 seeds).
# Evaluates AIC model selection (common vs. layer-specific smooth),
# computes post-hoc contrasts (emmeans), verifies assumptions via unconditional
# DHARMa simulated residuals, and generates empirical marginal predictions
# (ggeffects with margin = "empirical") and publication-grade CI plots for MSE.
# ==============================================================================

suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
  library(mgcv)
  library(emmeans)
  library(ggplot2)
  library(ggeffects)
  library(DHARMa)
})

# 1. Load Data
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

cand_ablation <- c(
  file.path(script_dir, "data/inference_ablation_submaps.csv"),
  file.path(repo_root, "data/dnn_evaluation_outputs/inference_ablation_submaps.csv")
)
csv_path <- cand_ablation[file.exists(cand_ablation)][1]
cat(sprintf("Loading ablation evaluations from: %s\n", csv_path))
df <- read.csv(csv_path, stringsAsFactors = FALSE)

# Compute submap MSE (landscape 'all' microhabitat)
# If mse_all exists, use it directly; otherwise square rmse_all
if ("mse_all" %in% names(df)) {
  df$MSE <- df$mse_all
} else {
  df$MSE <- df$rmse_all^2
}

# Classify daypart / time_class from flight name
df$time_class <- sapply(df$flight, function(fl) {
  parts <- strsplit(fl, "_")[[1]]
  t_str <- tail(parts, 1)
  hr <- as.numeric(substr(t_str, 1, 2))
  if (hr %in% c(6, 7)) {
    return("morning")
  } else if (hr %in% c(17, 18)) {
    return("evening")
  } else {
    return("midday")
  }
})

# Filter specifically for Noon (Midday: 08:00 - 16:00) flights
cat("Filtering dataset for Noon (Midday: 08:00 - 16:00) flights...\n")
df <- df %>% filter(time_class == "midday")
cat(sprintf("Retained %d submap evaluations across %d noon flights: %s\n",
            nrow(df), length(unique(df$flight)), paste(unique(df$flight), collapse = ", ")))

# Average across the 3 seeds per (spatial_size, condition, flight, submap)
df_avg <- df %>%
  group_by(spatial_size, condition, flight, submap) %>%
  summarise(
    MSE = mean(MSE, na.rm = TRUE),
    rmse_all = mean(rmse_all, na.rm = TRUE),
    mae_all = mean(mae_all, na.rm = TRUE),
    .groups = "drop"
  )

# Define physical raster layers and architectural components to evaluate
ablation_layers <- c("real_solar", "skyview", "height", "shade", "TGI")
arch_layers <- c("no_pooling", "no_film", "meteo_zero")
all_eval_layers <- c(ablation_layers, arch_layers)

results_list <- list()
aic_list <- list()
preds_grid_list <- list()
dharma_list <- list()

simulate_dharma_bam_unconditional <- function(mod, data, analysis_name, model_label, nsim = 500, seed = 42) {
  set.seed(seed)
  # Predict fixed + smooth terms on log-link scale, excluding flight, submap, and submap:condition REs
  ex_re <- grep("flight|submap", sapply(mod$smooth, function(s) s$label), value = TRUE)
  eta_fixed <- as.numeric(predict(mod, newdata = data, type = "link", exclude = ex_re))
  vc <- gam.vcomp(mod, rescale = FALSE)
  re_sd_fl <- vc["s(flight)", "std.dev"]
  re_sd_sub <- vc["s(submap)", "std.dev"]
  sc_row <- grep("submap.*condition", rownames(vc), value = TRUE)[1]
  re_sd_sc <- vc[sc_row, "std.dev"]
  alpha <- 1 / mod$sig2

  fl_idx <- as.integer(factor(data$flight))
  sub_idx <- as.integer(factor(data$submap))
  sc_idx <- as.integer(interaction(data$submap, data$condition, drop = TRUE))
  n_flights <- max(fl_idx)
  n_subs <- max(sub_idx)
  n_sc <- max(sc_idx)
  n_obs <- nrow(data)

  sim_matrix <- replicate(nsim, {
    re_draw <- rnorm(n_flights, mean = 0, sd = re_sd_fl)[fl_idx] +
               rnorm(n_subs, mean = 0, sd = re_sd_sub)[sub_idx] +
               rnorm(n_sc, mean = 0, sd = re_sd_sc)[sc_idx]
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
    Simulation_Type = "unconditional (re-drawn flight + submap + submap:condition RE)",
    N = n_obs,
    KS_p = round(u$p.value, 4),
    Dispersion_ratio = round(unname(d$statistic), 3),
    Dispersion_p = round(d$p.value, 4),
    Outlier_p = round(o$p.value, 4),
    stringsAsFactors = FALSE
  )
}

stat_res_dir <- file.path(script_dir, "results")
output_fig_dir <- stat_res_dir
output_res_dir <- stat_res_dir
rev_fig_dir <- file.path(repo_root, "figures")
rev_res_dir <- file.path(repo_root, "data/dnn_evaluation_outputs")
ms_dir <- rev_fig_dir

dir.create(output_fig_dir, showWarnings = FALSE, recursive = TRUE)
dir.create(output_res_dir, showWarnings = FALSE, recursive = TRUE)
dir.create(rev_fig_dir, showWarnings = FALSE, recursive = TRUE)
dir.create(rev_res_dir, showWarnings = FALSE, recursive = TRUE)
dir.create(stat_res_dir, showWarnings = FALSE, recursive = TRUE)
dir.create(ms_dir, showWarnings = FALSE, recursive = TRUE)

cat("==============================================================================\n")
cat(" FITTING PAIRWISE GAMMs FOR FINAL MODEL ABLATION EXPERIMENT (ANCHORED MSE)\n")
cat("==============================================================================\n")

for (abl_layer in all_eval_layers) {
  cat(sprintf("\n--- Evaluating: Baseline Control vs. %s ---\n", abl_layer))
  
  df_pair <- df_avg %>% filter(condition %in% c("baseline", abl_layer))
  df_pair$condition <- relevel(factor(df_pair$condition), ref = "baseline")
  df_pair$flight <- factor(df_pair$flight)
  df_pair$submap <- factor(df_pair$submap)
  
  # Dynamically set k based on number of spatial sizes available
  n_sizes <- length(unique(df_pair$spatial_size))
  k_val <- min(8, n_sizes - 1)

  # Fit Model 1: Common Smooth across spatial tile sizes (with flight + submap + submap:condition RE)
  m1 <- bam(
    MSE ~ s(spatial_size, k = k_val) + condition + s(flight, bs = "re") + s(submap, bs = "re") + s(submap, condition, bs = "re"),
    family = Gamma(link = "log"),
    data = df_pair
  )
  
  # Fit Model 2: Condition-Specific Smooth (by = condition, with flight + submap + submap:condition RE)
  m2 <- bam(
    MSE ~ s(spatial_size, by = condition, k = k_val) + condition + s(flight, bs = "re") + s(submap, bs = "re") + s(submap, condition, bs = "re"),
    family = Gamma(link = "log"),
    data = df_pair
  )
  
  aic1 <- AIC(m1)
  aic2 <- AIC(m2)
  delta_aic <- aic1 - aic2
  
  # Choose model based on AIC: if delta_aic > 2, select m2, otherwise m1
  if (delta_aic > 2.0) {
    chosen_model <- m2
    chosen_name <- "m2 (layer-specific)"
    chosen_formula <- "s(spatial_size, by = condition) + condition"
    chosen_aic <- aic2
  } else {
    chosen_model <- m1
    chosen_name <- "m1 (common)"
    chosen_formula <- "s(spatial_size) + condition"
    chosen_aic <- aic1
  }
  
  cat(sprintf("  Model 1 AIC: %.2f | Model 2 AIC: %.2f | Delta AIC: %+.2f -> Chosen: %s\n",
              aic1, aic2, delta_aic, chosen_name))
  
  aic_list[[abl_layer]] <- data.frame(
    condition = abl_layer,
    AIC_m1 = round(aic1, 2),
    AIC_m2 = round(aic2, 2),
    Delta_AIC = round(delta_aic, 2),
    Chosen_Model = chosen_name,
    stringsAsFactors = FALSE
  )
  
  # Post-hoc contrast against baseline (ratio of MSEs) + paired submap Wilcoxon check
  emm <- emmeans(chosen_model, ~ condition, type = "response")
  cont <- as.data.frame(pairs(emm, reverse = TRUE))
  ww <- tidyr::pivot_wider(df_pair[, c("spatial_size", "flight", "submap", "condition", "MSE")],
                           names_from = condition, values_from = MSE)
  ww$lr <- log(ww[[abl_layer]] / ww$baseline)
  ps <- ww %>% group_by(flight, submap) %>% summarise(lr = mean(lr), .groups = "drop")
  cont$n_submaps_higher <- sum(ps$lr > 0)
  cont$n_submaps_lower <- sum(ps$lr < 0)
  cont$n_submaps_total <- nrow(ps)
  cont$wilcox_p <- suppressWarnings(wilcox.test(ps$lr, exact = FALSE)$p.value)
  cont$condition <- abl_layer
  cont$chosen_model <- chosen_name
  cont$AIC <- round(chosen_aic, 2)
  results_list[[abl_layer]] <- cont

  # Unconditional DHARMa simulated residual diagnostics
  dharma_list[[abl_layer]] <- simulate_dharma_bam_unconditional(
    chosen_model,
    df_pair,
    analysis_name = "3. Ablation GAMM",
    model_label = sprintf("Baseline vs. %s (%s)", abl_layer, chosen_name)
  )
  
  # Compute Population-level Marginal Predictions across spatial size (excluding REs)
  cat(sprintf("  Computing population-level marginal predictions for %s...\n", abl_layer))
  eval_sizes <- seq(min(df_pair$spatial_size), max(df_pair$spatial_size), by = 1)
  grid <- expand.grid(
    spatial_size = eval_sizes,
    condition = levels(df_pair$condition),
    stringsAsFactors = FALSE
  )
  grid$flight <- factor(levels(df_pair$flight)[1], levels = levels(df_pair$flight))
  grid$submap <- factor(levels(df_pair$submap)[1], levels = levels(df_pair$submap))
  ex_re <- grep("flight|submap", sapply(chosen_model$smooth, function(s) s$label), value = TRUE)
  pr <- predict(chosen_model, newdata = grid, type = "link", se.fit = TRUE, exclude = ex_re)
  grid$x <- grid$spatial_size
  grid$group <- grid$condition
  grid$predicted <- exp(pr$fit)
  grid$std.error <- exp(pr$fit) * pr$se.fit
  grid$conf.low <- exp(pr$fit - 1.96 * pr$se.fit)
  grid$conf.high <- exp(pr$fit + 1.96 * pr$se.fit)
  grid$comparison <- abl_layer
  grid$condition_type <- ifelse(grid$condition == "baseline", "Baseline Control", paste("Ablated", abl_layer))
  
  preds_grid_list[[abl_layer]] <- grid
  if (abl_layer %in% c("real_solar", "no_pooling")) {
    cat(sprintf("  Discrete marginal MSEs for %s (1, 15, 31, 81 px):\n", abl_layer))
    print(grid %>% filter(spatial_size %in% c(1, 15, 31, 81)) %>% select(condition, spatial_size, predicted, conf.low, conf.high))
  }
  
  # Generate individual plot for this layer
  col_vals <- c("Baseline Control" = "#1f77b4")
  col_vals[paste("Ablated", abl_layer)] <- "#d62728"
  
  df_pair$condition_type <- ifelse(df_pair$condition == "baseline", "Baseline Control", paste("Ablated", abl_layer))
  
  p_ind <- ggplot(grid, aes(x = spatial_size, y = predicted, color = condition_type, fill = condition_type)) +
    geom_point(data = df_pair, aes(x = spatial_size, y = MSE, color = condition_type),
               position = position_jitter(width = 0.8), alpha = 0.20, size = 1.5, inherit.aes = FALSE) +
    geom_ribbon(aes(ymin = conf.low, ymax = conf.high), alpha = 0.25, color = NA) +
    geom_line(linewidth = 1.2) +
    scale_color_manual(values = col_vals) +
    scale_fill_manual(values = col_vals) +
    labs(
      title = paste("Final Model (FullResDilatedCNN): Baseline vs. Ablated", abl_layer),
      subtitle = sprintf("Empirical Margins | MSE Ratio = %.3f (%+.1f%% MSE, p = %.2e)",
                         cont$ratio, (cont$ratio - 1) * 100, cont$p.value),
      x = "Spatial Tile Size (pixels, 0.15 m/px)",
      y = expression(paste("Predicted Mean Square Error (MSE, ", degree, "C"^2, ")")),
      color = "Condition", fill = "Condition"
    ) +
    theme_minimal() +
    theme(
      panel.grid = element_blank(),
      panel.border = element_rect(color = "black", fill = NA, linewidth = 0.8),
      legend.position = "bottom",
      plot.title = element_text(face = "bold", size = 13, hjust = 0.5),
      plot.subtitle = element_text(size = 11, hjust = 0.5)
    )
  
  # Save per-layer plot into results/
  ind_plot_file <- file.path(output_fig_dir, sprintf("Figure_final_model_%s_vs_baseline_CI.png", abl_layer))
  ggsave(ind_plot_file, p_ind, dpi = 300, width = 2400, height = 1600, units = "px", bg = "white")
}

# ------------------------------------------------------------------------------
# 2. Combined 5-Panel Physical Layer Plot (Figure 6 / Figure_final_model_pairwise_CI.png)
# ------------------------------------------------------------------------------
df_all_grid <- do.call(rbind, preds_grid_list[ablation_layers])
df_all_grid$comparison <- factor(df_all_grid$comparison, levels = ablation_layers)
df_all_grid$is_baseline <- ifelse(df_all_grid$condition == "baseline", "Intact", "Permuted")
df_all_grid$tile_width_m <- df_all_grid$spatial_size * 0.15

p_combined <- ggplot(df_all_grid, aes(x = tile_width_m, y = predicted, color = is_baseline, fill = is_baseline)) +
  geom_ribbon(aes(ymin = conf.low, ymax = conf.high), alpha = 0.25, color = NA) +
  geom_line(linewidth = 1.2) +
  facet_wrap(~ comparison, ncol = 3, axes = "all",
             labeller = as_labeller(c(
               "real_solar" = "(a) Solar Radiation",
               "skyview"    = "(b) Skyview Factor",
               "height"     = "(c) Obstacle Height",
               "shade"      = "(d) Binary Shade",
               "TGI"        = "(e) Vegetation Index"
             ))) +
  scale_color_manual(values = c("Intact" = "#1f77b4", "Permuted" = "#d62728")) +
  scale_fill_manual(values = c("Intact" = "#1f77b4", "Permuted" = "#d62728")) +
  scale_x_continuous(breaks = c(0, 2, 4, 6, 8, 10, 12)) +
  labs(
    x = "Tile Width (m)",
    y = expression(paste("Predicted Mean Squared Error (MSE, ", degree, "C"^2, ")")),
    color = "Condition", fill = "Condition"
  ) +
  theme_minimal() +
  theme(
    panel.grid = element_blank(),
    panel.border = element_rect(color = "black", fill = NA, linewidth = 0.8),
    strip.text = element_text(size = 12, face = "bold", hjust = 0),
    axis.title = element_text(size = 13),
    axis.text = element_text(size = 10),
    legend.position = "bottom",
    legend.box = "horizontal",
    plot.title = element_blank(),
    plot.subtitle = element_blank()
  )

comb_plot_file <- file.path(output_fig_dir, "Figure_final_model_pairwise_CI.png")
ggsave(comb_plot_file, p_combined, dpi = 300, width = 3200, height = 2000, units = "px", bg = "white")
cat(sprintf("\nSaved 5-panel combined comparison plot to: %s\n", comb_plot_file))

# Copy to revision manuscript folder and revision figures folder
file.copy(comb_plot_file, file.path(rev_fig_dir, "Figure 6.png"), overwrite = TRUE)

# ------------------------------------------------------------------------------
# 2b. Combined 3-Panel Architecture Ablation Plot (Supplementary Fig. S2)
# ------------------------------------------------------------------------------
df_arch_grid <- do.call(rbind, preds_grid_list[arch_layers])
df_arch_grid$comparison <- factor(df_arch_grid$comparison, levels = arch_layers)
df_arch_grid$is_baseline <- ifelse(df_arch_grid$condition == "baseline", "Intact", "Modified")
df_arch_grid$tile_width_m <- df_arch_grid$spatial_size * 0.15

p_arch <- ggplot(df_arch_grid, aes(x = tile_width_m, y = predicted, color = is_baseline, fill = is_baseline)) +
  geom_ribbon(aes(ymin = conf.low, ymax = conf.high), alpha = 0.25, color = NA) +
  geom_line(linewidth = 1.2) +
  facet_wrap(~ comparison, ncol = 3, axes = "all",
             labeller = as_labeller(c(
               "no_pooling" = "(a) Tile-Wide Summaries",
               "no_film"    = "(b) Weather-Adjustment Layers (FiLM)",
               "meteo_zero" = "(c) Weather Inputs Set to Zero"
             ))) +
  scale_color_manual(values = c("Intact" = "#1f77b4", "Modified" = "#d62728")) +
  scale_fill_manual(values = c("Intact" = "#1f77b4", "Modified" = "#d62728")) +
  scale_x_continuous(breaks = c(0, 2, 4, 6, 8, 10, 12)) +
  labs(
    x = "Tile Width (m)",
    y = expression(paste("Predicted Mean Squared Error (MSE, ", degree, "C"^2, ")")),
    color = "Condition", fill = "Condition"
  ) +
  theme_minimal() +
  theme(
    panel.grid = element_blank(),
    panel.border = element_rect(color = "black", fill = NA, linewidth = 0.8),
    strip.text = element_text(size = 11, face = "bold", hjust = 0),
    axis.title = element_text(size = 13),
    axis.text = element_text(size = 10),
    legend.position = "bottom",
    legend.box = "horizontal",
    plot.title = element_blank(),
    plot.subtitle = element_blank()
  )

arch_plot_file <- file.path(output_fig_dir, "Figure_final_model_architecture_CI.png")
ggsave(arch_plot_file, p_arch, dpi = 300, width = 12, height = 4.2, units = "in", bg = "white")
file.copy(arch_plot_file, file.path(rev_fig_dir, "Figure_final_model_architecture_CI.png"), overwrite = TRUE)

# ------------------------------------------------------------------------------
# 3. Output Tables
# ------------------------------------------------------------------------------
df_aic <- do.call(rbind, aic_list)
df_results <- do.call(rbind, results_list)
df_results$pct_change <- round((df_results$ratio - 1) * 100, 1)
df_results$signif <- case_when(
  df_results$p.value < 0.001 ~ "***",
  df_results$p.value < 0.01  ~ "**",
  df_results$p.value < 0.05  ~ "*",
  df_results$p.value < 0.1   ~ ".",
  TRUE ~ "ns"
)

cat("\n==============================================================================\n")
cat(" AIC MODEL SELECTION SUMMARY (ANCHORED MSE)\n")
cat("==============================================================================\n")
print(df_aic, row.names = FALSE)

cat("\n==============================================================================\n")
cat(" PAIRWISE CONTRASTS SUMMARY (AIC-SELECTED MODELS, ANCHORED MSE RATIOS)\n")
cat("==============================================================================\n")
print(df_results[, c("condition", "chosen_model", "AIC", "ratio", "pct_change", "SE", "t.ratio", "p.value", "signif", "n_submaps_higher", "n_submaps_lower", "n_submaps_total", "wilcox_p")], row.names = FALSE)

write.csv(df_aic, file.path(output_res_dir, "final_model_ablation_aic_selection.csv"), row.names = FALSE)
write.csv(df_results, file.path(output_res_dir, "final_model_pairwise_ablation_contrasts.csv"), row.names = FALSE)
write.csv(df_aic, file.path(rev_res_dir, "final_model_ablation_aic_selection.csv"), row.names = FALSE)
write.csv(df_results, file.path(rev_res_dir, "final_model_pairwise_ablation_contrasts.csv"), row.names = FALSE)
write.csv(df_aic, file.path(stat_res_dir, "final_model_ablation_aic_selection.csv"), row.names = FALSE)
write.csv(df_results, file.path(stat_res_dir, "final_model_pairwise_ablation_contrasts.csv"), row.names = FALSE)

df_dharma <- do.call(rbind, dharma_list)
cat("\n==============================================================================\n")
cat(" UNCONDITIONAL DHARMa RESIDUAL DIAGNOSTICS (ABLATION GAMMs, 500 SIMULATIONS)\n")
cat("==============================================================================\n")
print(df_dharma, row.names = FALSE)

write.csv(df_dharma, file.path(stat_res_dir, "dharma_ablation_gamms.csv"), row.names = FALSE)
summary_path <- file.path(stat_res_dir, "dharma_diagnostics_summary.csv")
existing_summary <- if (file.exists(summary_path)) read.csv(summary_path, stringsAsFactors = FALSE) %>% filter(Analysis != "3. Ablation GAMM") else data.frame()
write.csv(bind_rows(existing_summary, df_dharma), summary_path, row.names = FALSE)

cat(sprintf("\nSaved CSV tables to %s, %s, and %s\n", output_res_dir, rev_res_dir, stat_res_dir))
