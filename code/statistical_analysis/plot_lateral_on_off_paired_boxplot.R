# ==============================================================================
# Paired per-submap MSE: physical model without vs with lateral exchange.
# One boxed panel per microhabitat, (a) open and (b) shade. Each submap keeps the
# same horizontal jitter in both boxes; a line joins its two values, green where
# lateral exchange lowered the MSE and red where it raised it. The improved/total
# counts are printed for the figure caption, not drawn.
# Input : data/errors_per_submap.csv
# Env   : INPUT_CSV, WITH_MODEL, WITHOUT_MODEL, OFFSET (default eq2_open),
#         METRIC (default MSE), OUT_TAG
# ==============================================================================

suppressPackageStartupMessages({ library(dplyr); library(tidyr); library(ggplot2) })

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

env_csv   <- Sys.getenv("INPUT_CSV", "")
input_csv <- if (nzchar(env_csv)) env_csv else default_csv
model_names  <- c(without = Sys.getenv("WITHOUT_MODEL", "Physical, no lateral"),
                  with    = Sys.getenv("WITH_MODEL",    "Physical, with lateral"))
model_labels <- c(without = "Without lateral\nexchange", with = "With lateral\nexchange")
offset_use <- Sys.getenv("OFFSET", "eq2_open")
metric     <- Sys.getenv("METRIC", "MSE")
out_tag    <- Sys.getenv("OUT_TAG", "")

raw <- read.csv(input_csv, check.names = FALSE, stringsAsFactors = FALSE)
stopifnot(all(model_names %in% raw$model))

d <- raw %>%
  filter(offset == offset_use, model %in% model_names, microhabitat %in% c("open", "shade")) %>%
  mutate(state     = names(model_names)[match(model, model_names)],
         model     = factor(model_labels[state], levels = model_labels),
         habitat   = factor(ifelse(microhabitat == "open", "(a) Open ground", "(b) Shaded ground"),
                            levels = c("(a) Open ground", "(b) Shaded ground")),
         submap_id = paste(flight, submap, sep = "_"),
         value     = .data[[metric]]) %>%
  group_by(habitat, submap_id) %>% filter(n() == 2) %>% ungroup()

# Fixed jitter per submap so its two points line up
set.seed(0)
jit <- d %>% distinct(submap_id) %>% mutate(jx = runif(n(), -0.15, 0.15))
d <- d %>% left_join(jit, by = "submap_id") %>% mutate(x = as.numeric(model) + jx)

seg <- d %>%
  select(habitat, submap_id, state, x, value) %>%
  pivot_wider(names_from = state, values_from = c(x, value)) %>%
  transmute(habitat, submap_id, x0 = x_without, x1 = x_with, y0 = value_without, y1 = value_with,
            better = y1 < y0)

counts <- seg %>% group_by(habitat) %>%
  summarise(label = sprintf("lateral lowers %s in %d/%d", metric, sum(better), n()), .groups = "drop")
cat("For the caption:\n"); print(as.data.frame(counts), row.names = FALSE)

unit_lab <- if (metric == "MSE") expression("Per-submap MSE (" * degree * C^2 * ")") else
            sprintf("Per-submap %s (°C)", metric)

p <- ggplot(d, aes(x = as.numeric(model), y = value)) +
  geom_segment(data = seg, aes(x = x0, xend = x1, y = y0, yend = y1, colour = better),
               alpha = 0.45, linewidth = 0.6, inherit.aes = FALSE) +
  scale_colour_manual(values = c(`TRUE` = "#2ca02c", `FALSE` = "#d62728"), guide = "none") +
  geom_boxplot(aes(group = model), width = 0.5, outlier.shape = NA, fill = NA, colour = "black", linewidth = 0.5) +
  geom_point(aes(x = x, fill = model), shape = 21, size = 2.2, colour = "white", stroke = 0.4) +
  scale_fill_manual(values = c("#e45756", "#7b3fb3"), guide = "none") +
  scale_x_continuous(breaks = seq_along(model_labels), labels = model_labels, limits = c(0.5, length(model_labels) + 0.5)) +
  { if (nzchar(Sys.getenv("LOG_SCALE"))) scale_y_log10() else scale_y_continuous() } +   # linear by default; LOG_SCALE=1 for a log axis
  facet_wrap(~ habitat) +
  labs(x = NULL, y = unit_lab) +
  theme_bw(base_size = 12) +
  theme(strip.background = element_blank(), strip.text = element_text(size = 12, face = "bold", hjust = 0),
        panel.grid = element_blank(), panel.border = element_rect(colour = "black", linewidth = 0.6))

stat_res_dir <- file.path(script_dir, "results")
dir.create(stat_res_dir, showWarnings = FALSE, recursive = TRUE)
fig_out_dir <- file.path(repo_root, "figures")
dir.create(fig_out_dir, showWarnings = FALSE, recursive = TRUE)

for (fd in unique(c(stat_res_dir, fig_out_dir))) {
  p_out <- file.path(fd, sprintf("Figure_lateral_on_off_paired_boxplot%s.png", out_tag))
  p_pdf <- file.path(fd, sprintf("Figure_lateral_on_off_paired_boxplot%s.pdf", out_tag))
  ggsave(p_out, p, width = 8, height = 5.5, dpi = 300)
  ggsave(p_pdf, p, width = 8, height = 5.5)
  cat("saved", p_out, "and", p_pdf, "\n")
}

