#!/usr/bin/env Rscript
# Match the MENTOR-EV hierarchical clustering step without rendering plots.

args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 4L)
size <- as.integer(args[4L])
raw <- data.table::fread(args[1L], header = TRUE, sep = "\t", nThread = 8L)
labels <- raw[[1L]]
stopifnot(nrow(raw) == size, ncol(raw) == size + 1L,
          identical(names(raw)[-1L], labels), !anyDuplicated(labels))

# RWR writes the lower triangle, with NA on the diagonal and above it.
# stats::as.dist traverses that triangle column by column.
compact <- numeric(as.double(size) * (size - 1L) / 2)
offset <- 0
for (column in seq_len(size - 1L)) {
    count <- size - column
    values <- raw[[column + 1L]][seq.int(column + 1L, size)]
    stopifnot(length(values) == count, all(is.finite(values)), all(values >= 0))
    compact[seq.int(offset + 1, length.out = count)] <- values
    offset <- offset + count
}
rm(raw)
distances <- structure(compact, Size = size, Labels = labels, class = "dist")
rm(compact)
tree <- stats::hclust(distances, method = args[3L])

# Negative hclust merge values index leaves. Positive values index prior merges.
node_id <- function(child) ifelse(child < 0L, -child - 1L, size + child - 1L)
leaves <- data.table::data.table(node_id = seq_len(size) - 1L, left_id = -1L,
                                 right_id = -1L, height = 0, label = labels)
merges <- data.table::data.table(node_id = size + seq_len(size - 1L) - 1L,
                                 left_id = node_id(tree$merge[, 1L]), right_id = node_id(tree$merge[, 2L]),
                                 height = tree$height, label = NA_character_)
data.table::fwrite(data.table::rbindlist(list(leaves, merges)), args[2L], sep = "\t", na = "NA")
