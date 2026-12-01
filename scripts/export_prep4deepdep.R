# Export the DeepDEP reference data bundled with Prep4DeepDEP (.RData) to
# plain text so Python can read it. Called by scripts/prepare_model_inputs.py.
#
# Usage: Rscript export_prep4deepdep.R <dir with .RData files> <output dir>
# Writes:
#   deepdep_expression_genes.tsv   Gene, Mean   (6,016 rows, DeepDEP order)
#   deepdep_dep_genes.tsv          Gene         (1,298 rows)
#   cgp_fingerprint_long.tsv       GeneSet, Gene (one row per membership = 1)
#   cgp_gene_sets.tsv              GeneSet      (all 3,115 sets, original order)

args <- commandArgs(trailingOnly = TRUE)
src <- args[1]
out <- args[2]
dir.create(out, showWarnings = FALSE, recursive = TRUE)

load_one <- function(file, name) {
  e <- new.env()
  loaded <- load(file.path(src, file), envir = e)
  stopifnot(identical(loaded, name))
  get(name, envir = e)
}

exp.index <- load_one("ccle_exp_for_missing_value_6016.RData", "exp.index")
stopifnot(nrow(exp.index) == 6016, identical(colnames(exp.index), c("Gene", "Mean")))
write.table(exp.index, file.path(out, "deepdep_expression_genes.tsv"),
            sep = "\t", quote = FALSE, row.names = FALSE)

dep.data <- load_one("default_dep_genes_1298.RData", "dep.data")
stopifnot(nrow(dep.data) == 1298)
write.table(dep.data, file.path(out, "deepdep_dep_genes.tsv"),
            sep = "\t", quote = FALSE, row.names = FALSE)

# Row 1 holds gene symbols; column 1 holds gene-set names ("GeneSet" header).
fp <- load_one("gene_fingerprints_CGP.RData", "fingerprint")
genes <- as.character(unlist(fp[1, -1]))
sets <- as.character(fp[-1, 1])
values <- as.matrix(fp[-1, -1])
stopifnot(length(sets) == 3115, all(values %in% c("0", "1", 0, 1)))
hit <- which(values == "1" | values == 1, arr.ind = TRUE)
long <- data.frame(GeneSet = sets[hit[, 1]], Gene = genes[hit[, 2]])
long <- long[order(match(long$GeneSet, sets), long$Gene), ]
write.table(long, file.path(out, "cgp_fingerprint_long.tsv"),
            sep = "\t", quote = FALSE, row.names = FALSE)
write.table(data.frame(GeneSet = sets), file.path(out, "cgp_gene_sets.tsv"),
            sep = "\t", quote = FALSE, row.names = FALSE)
cat("exported", nrow(exp.index), "expression genes,", nrow(dep.data), "DepOIs,",
    length(sets), "gene sets,", nrow(long), "memberships\n")
