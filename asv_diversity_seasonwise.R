# asv_diversity_seasonwise.R
# ---------------------------------------------------------------------------
# ASV-level alpha + beta diversity, season by season, in R (phyloseq + vegan).
# This is the R side of the ASV diversity analysis; the dashboard's Python
# version (asv.py) uses the same filtering and rarefaction depth, so the two
# can be cross-checked against each other.
#
# Stage is NOT used as an analysis variable. It is used only for the optional
# Fresh-stage baseline check at the end (Side vs Under should not differ at
# Fresh, before the carcass has changed the soil).
#
# Inputs (edit paths below):
#   ASV table    samples x ASV hashes (.csv or .tsv), OR the QIIME 2
#                table.qza / feature-table.tsv
#   Taxonomy     ASV hash x Kingdom..Species (.csv or .tsv), OR QIIME 2 taxonomy.qza
#   Metadata     meta-ch3-new2.txt (sample.id, Season, ADH, Stage, Family=position, Order)
#   Tree         OPTIONAL rooted-tree.qza / .nwk -> enables Faith's PD + UniFrac
#
# install.packages(c("vegan", "tidyverse"))
# BiocManager::install("phyloseq")
# (optional, to read .qza directly) remotes::install_github("jbisanz/qiime2R")
# ---------------------------------------------------------------------------

suppressPackageStartupMessages({
  library(phyloseq)
  library(vegan)
  library(dplyr)
  library(tidyr)
  library(ggplot2)
})

# ---- Paths ---------------------------------------------------------------
data_dir      <- "C:/Users/vidus/OneDrive/Documents/Desktop/Benbow RA/Re_ Datasets"
asv_table_fp  <- file.path(data_dir, "ASV_table.csv")     # samples x ASVs  <- change to your file name
taxonomy_fp   <- file.path(data_dir, "ASV_taxonomy.csv")  # ASV x ranks     <- change to your file name
metadata_fp   <- file.path(data_dir, "meta-ch3-new2.txt")
tree_fp       <- NA   # e.g. file.path(data_dir, "rooted-tree.nwk"); NA = no phylogenetic metrics
out_dir       <- file.path(data_dir, "asv_diversity_out")
depth         <- 7000
set.seed(0)
dir.create(out_dir, showWarnings = FALSE)

# ---- Load ----------------------------------------------------------------
# Reads .csv (comma) or .tsv/.txt (tab); first column = row names.
read_tab <- function(fp) {
  sep <- if (grepl("\\.csv$", tolower(fp))) "," else "\t"
  read.table(fp, sep = sep, header = TRUE, row.names = 1, check.names = FALSE,
             na.strings = c("NA", ""), stringsAsFactors = FALSE, quote = "\"", comment.char = "")
}

if (grepl("\\.qza$", asv_table_fp)) {
  otu <- qiime2R::read_qza(asv_table_fp)$data          # ASVs x samples
} else {
  otu <- as.matrix(read_tab(asv_table_fp))
  # Orientation: ASV hashes are 32-char hex. Make taxa_are_rows = TRUE.
  if (mean(grepl("^[0-9a-f]{32}$", colnames(otu))) > mean(grepl("^[0-9a-f]{32}$", rownames(otu))))
    otu <- t(otu)
}

if (grepl("\\.qza$", taxonomy_fp)) {
  tax <- qiime2R::parse_taxonomy(qiime2R::read_qza(taxonomy_fp)$data)
} else {
  tax <- read_tab(taxonomy_fp)
}
tax <- as.matrix(tax[, intersect(c("Kingdom","Phylum","Class","Order","Family","Genus","Species"), colnames(tax))])

meta <- read.delim(metadata_fp, stringsAsFactors = FALSE, check.names = FALSE)
meta <- meta[trimws(tolower(meta$Order)) == "soil", ]
rownames(meta) <- meta$sample.id
meta$Position <- meta$Family   # metadata "Family" column = Side/Under, not taxonomy
meta$Family <- NULL            # avoid clashing with the taxonomy Family rank

ps <- phyloseq(otu_table(otu, taxa_are_rows = TRUE),
               tax_table(tax),
               sample_data(meta))
if (!is.na(tree_fp)) {
  tree <- if (grepl("\\.qza$", tree_fp)) qiime2R::read_qza(tree_fp)$data else ape::read.tree(tree_fp)
  ps <- merge_phyloseq(ps, phy_tree(tree))
}
cat("Loaded:", nsamples(ps), "samples x", ntaxa(ps), "ASVs\n")

# ---- Filter (same rules as asv.py) ---------------------------------------
tt <- as.data.frame(tax_table(ps))
keep <- tolower(tt$Kingdom) %in% c("bacteria", "archaea") &
        !grepl("mitochondria", tolower(tt$Family)) &
        !grepl("chloroplast", tolower(tt$Order)) &
        !grepl("chloroplast", tolower(tt$Class))
keep[is.na(keep)] <- FALSE
ps <- prune_taxa(keep, ps)
cat("After removing Unassigned / non-prokaryote / mitochondria / chloroplast:", ntaxa(ps), "ASVs\n")

# ---- Rarefy --------------------------------------------------------------
cat("Samples below depth", depth, ":", sum(sample_sums(ps) < depth), "\n")
ps_r <- rarefy_even_depth(ps, sample.size = depth, rngseed = 0, replace = FALSE,
                          trimOTUs = TRUE, verbose = FALSE)
cat("After rarefaction:", nsamples(ps_r), "samples x", ntaxa(ps_r), "ASVs\n")

# ---- Alpha diversity -----------------------------------------------------
alpha <- estimate_richness(ps_r, measures = c("Observed", "Chao1", "Shannon"))
alpha$sample.id <- sample_names(ps_r)
if (!is.null(phy_tree(ps_r, errorIfNULL = FALSE))) {
  alpha$FaithPD <- picante::pd(t(as(otu_table(ps_r), "matrix")), phy_tree(ps_r))$PD
}
alpha <- left_join(alpha, meta, by = "sample.id")
write.csv(alpha, file.path(out_dir, "asv_alpha_diversity.csv"), row.names = FALSE)

metrics <- intersect(c("Observed", "Chao1", "Shannon", "FaithPD"), colnames(alpha))

# Season-wise: Side vs Under within each season (Wilcoxon), BH across seasons
alpha_tests <- alpha %>%
  pivot_longer(all_of(metrics), names_to = "metric", values_to = "value") %>%
  group_by(metric, Season) %>%
  summarise(n = n(),
            p_value = tryCatch(wilcox.test(value ~ Position)$p.value, error = function(e) NA_real_),
            .groups = "drop") %>%
  group_by(metric) %>%
  mutate(q_value = p.adjust(p_value, "BH")) %>% ungroup()
write.csv(alpha_tests, file.path(out_dir, "asv_alpha_side_vs_under_by_season.csv"), row.names = FALSE)
print(alpha_tests)

p_alpha <- alpha %>%
  pivot_longer(all_of(metrics), names_to = "metric", values_to = "value") %>%
  ggplot(aes(Position, value, fill = Position)) +
  geom_boxplot(outlier.shape = NA, alpha = 0.7) + geom_jitter(width = 0.15, size = 1) +
  facet_grid(metric ~ Season, scales = "free_y") +
  theme_bw() + labs(x = NULL, y = NULL, title = "ASV-level alpha diversity by season")
ggsave(file.path(out_dir, "asv_alpha_by_season.png"), p_alpha, width = 10, height = 8, dpi = 300)

# ---- Beta diversity: PCoA + PERMANOVA per season -------------------------
dist_list <- list(BrayCurtis = phyloseq::distance(ps_r, "bray"),
                  Jaccard    = phyloseq::distance(ps_r, "jaccard", binary = TRUE))
if (!is.null(phy_tree(ps_r, errorIfNULL = FALSE))) {
  dist_list$WeightedUniFrac   <- phyloseq::distance(ps_r, "wunifrac")
  dist_list$UnweightedUniFrac <- phyloseq::distance(ps_r, "unifrac")
}

sd_df <- data.frame(sample_data(ps_r))
perm_rows <- list()
for (dname in names(dist_list)) {
  D <- as.matrix(dist_list[[dname]])
  # All seasons: Season + Position (+ interaction)
  all_fit <- adonis2(as.dist(D) ~ Season * Position, data = sd_df, permutations = 999, by = "terms")
  write.csv(as.data.frame(all_fit), file.path(out_dir, paste0("permanova_all_", dname, ".csv")))
  # Within each season: Position only
  for (s in sort(unique(sd_df$Season))) {
    ids <- rownames(sd_df)[sd_df$Season == s]
    sub <- sd_df[ids, , drop = FALSE]
    if (length(unique(sub$Position)) < 2 || length(ids) < 4) next
    fit <- adonis2(as.dist(D[ids, ids]) ~ Position, data = sub, permutations = 999)
    perm_rows[[length(perm_rows) + 1]] <- data.frame(
      distance = dname, Season = s, n = length(ids),
      R2 = fit$R2[1], F = fit$F[1], p_value = fit$`Pr(>F)`[1])
  }
  # PCoA plot, faceted by season
  ord <- ordinate(ps_r, method = "PCoA", distance = dist_list[[dname]])
  p <- plot_ordination(ps_r, ord, color = "Position") +
    geom_point(size = 2) + facet_wrap(~ Season) + theme_bw() +
    labs(title = paste("ASV-level PCoA (", dname, ") by season"))
  ggsave(file.path(out_dir, paste0("pcoa_", dname, "_by_season.png")), p, width = 10, height = 7, dpi = 300)
}
perm_by_season <- bind_rows(perm_rows) %>%
  group_by(distance) %>% mutate(q_value = p.adjust(p_value, "BH")) %>% ungroup()
write.csv(perm_by_season, file.path(out_dir, "permanova_position_by_season.csv"), row.names = FALSE)
print(perm_by_season)

# ---- Fresh-stage baseline (Side vs Under should NOT differ at Fresh) ------
fresh_ids <- rownames(sd_df)[grepl("^fresh", trimws(tolower(sd_df$Stage)))]
fresh_rows <- list()
for (s in sort(unique(sd_df[fresh_ids, "Season"]))) {
  ids <- fresh_ids[sd_df[fresh_ids, "Season"] == s]
  sub <- sd_df[ids, , drop = FALSE]
  if (length(unique(sub$Position)) < 2 || length(ids) < 4) next
  D <- as.matrix(dist_list$BrayCurtis)[ids, ids]
  fit <- adonis2(as.dist(D) ~ Position, data = sub, permutations = 999)
  fresh_rows[[length(fresh_rows) + 1]] <- data.frame(Season = s, n = length(ids),
                                                     R2 = fit$R2[1], p_value = fit$`Pr(>F)`[1])
}
if (length(fresh_rows)) {
  fresh_tab <- bind_rows(fresh_rows)
  write.csv(fresh_tab, file.path(out_dir, "fresh_baseline_side_vs_under.csv"), row.names = FALSE)
  print(fresh_tab)
}

cat("\nDone. Outputs in:", out_dir, "\n")
