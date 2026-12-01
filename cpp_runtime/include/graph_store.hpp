#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace mentor {

struct LayerCsr {
  std::string name;
  bool directed = false;
  // Undirected layers store every edge in both rows. Directed layers store
  // their arcs here by source (row = source gene).
  std::vector<std::uint64_t> indptr;
  std::vector<std::uint32_t> indices;
  std::vector<double> weights;
  // Directed layers only: the same arcs by target (row = target gene), and an
  // undirected view with one edge per gene pair (the larger reciprocal weight).
  std::vector<std::uint64_t> in_indptr;
  std::vector<std::uint32_t> in_indices;
  std::vector<double> in_weights;
  std::vector<std::uint64_t> undirected_indptr;
  std::vector<std::uint32_t> undirected_indices;
  std::vector<double> undirected_weights;
  // Weighted degree in the undirected view, used by random walks.
  std::vector<double> degree_sums;
  std::uint32_t node_count = 0;
  std::uint64_t edge_count = 0;  // gene pairs for undirected layers, arcs for directed layers
  std::uint64_t stored_nnz = 0;

  // The undirected view: the layer itself when it is undirected. Walks and
  // layer presence use it, so a target-only gene still belongs to a directed layer.
  const std::vector<std::uint64_t>& walk_indptr() const { return directed ? undirected_indptr : indptr; }
  const std::vector<std::uint32_t>& walk_indices() const { return directed ? undirected_indices : indices; }
  const std::vector<double>& walk_weights() const { return directed ? undirected_weights : weights; }
  bool has_gene(std::uint32_t gene_index) const {
    const auto& offsets = walk_indptr();
    return offsets[gene_index] != offsets[gene_index + 1];
  }
};

class GraphStore {
 public:
  static GraphStore load(const std::string& store_dir);

  const std::vector<std::string>& gene_ids() const { return gene_ids_; }
  const std::vector<LayerCsr>& layers() const { return layers_; }
  const LayerCsr& aggregate_layer() const { return aggregate_layer_; }
  std::uint32_t num_genes() const { return static_cast<std::uint32_t>(gene_ids_.size()); }
  std::uint32_t num_layers() const { return static_cast<std::uint32_t>(layers_.size()); }

  bool has_gene(const std::string& gene_id) const;
  bool has_layer(const std::string& layer_name) const;
  std::uint32_t gene_index(const std::string& gene_id) const;
  std::size_t layer_index(const std::string& layer_name) const;
  const std::string& gene_id(std::uint32_t index) const;

 private:
  std::vector<std::string> gene_ids_;
  std::unordered_map<std::string, std::uint32_t> gene_to_index_;
  std::vector<LayerCsr> layers_;
  std::unordered_map<std::string, std::size_t> layer_name_to_index_;
  LayerCsr aggregate_layer_;
};

}  // namespace mentor
