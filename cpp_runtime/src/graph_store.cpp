#include "graph_store.hpp"

#include <iomanip>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace mentor {

namespace {

std::string join_path(const std::string& base_dir, const std::string& name) {
  if (base_dir.empty()) {
    return name;
  }
  if (base_dir.back() == '/') {
    return base_dir + name;
  }
  return base_dir + "/" + name;
}

template <typename T>
std::vector<T> read_binary_vector(const std::string& path) {
  std::ifstream handle(path, std::ios::binary | std::ios::ate);
  if (!handle) {
    throw std::runtime_error("Could not open binary file: " + path);
  }

  const auto end_position = handle.tellg();
  handle.seekg(0, std::ios::beg);
  const auto byte_size = static_cast<std::size_t>(end_position);
  if (byte_size % sizeof(T) != 0) {
    throw std::runtime_error("Binary file has invalid size for dtype: " + path);
  }

  std::vector<T> values(byte_size / sizeof(T));
  if (!values.empty()) {
    handle.read(reinterpret_cast<char*>(values.data()), static_cast<std::streamsize>(byte_size));
  }
  return values;
}

bool file_exists(const std::string& path) {
  std::ifstream handle(path, std::ios::binary);
  return static_cast<bool>(handle);
}

std::string layer_file_name(const std::size_t layer_index, const std::string& suffix) {
  std::ostringstream stream;
  stream << "layer_" << std::setw(4) << std::setfill('0') << layer_index << "_" << suffix << ".bin";
  return stream.str();
}

std::vector<std::string> read_binary_string_table(
    const std::string& data_path,
    const std::string& offsets_path) {
  const auto offsets = read_binary_vector<std::uint64_t>(offsets_path);
  if (offsets.empty()) {
    return {};
  }

  std::ifstream data_handle(data_path, std::ios::binary | std::ios::ate);
  if (!data_handle) {
    throw std::runtime_error("Could not open string table data file: " + data_path);
  }
  const auto data_size = static_cast<std::size_t>(data_handle.tellg());
  data_handle.seekg(0, std::ios::beg);
  std::string data(data_size, '\0');
  if (data_size > 0U) {
    data_handle.read(data.data(), static_cast<std::streamsize>(data_size));
  }

  if (offsets.back() != data.size()) {
    throw std::runtime_error("String table offsets do not match data size: " + offsets_path);
  }

  std::vector<std::string> values;
  values.reserve(offsets.size() - 1U);
  for (std::size_t index = 0; index + 1U < offsets.size(); ++index) {
    const auto start = offsets[index];
    const auto end = offsets[index + 1U];
    if (end < start || end > data.size()) {
      throw std::runtime_error("Invalid string table offsets in: " + offsets_path);
    }
    values.emplace_back(data.substr(static_cast<std::size_t>(start), static_cast<std::size_t>(end - start)));
  }
  return values;
}

std::vector<std::string> split_tab_line(const std::string& line) {
  std::vector<std::string> parts;
  std::stringstream stream(line);
  std::string part;
  while (std::getline(stream, part, '\t')) {
    parts.push_back(part);
  }
  return parts;
}

// Read weights stored as float64 (store v3) or float32 (store v2) into doubles.
std::vector<double> read_weights(const std::string& path, const std::size_t expected_count) {
  std::ifstream handle(path, std::ios::binary | std::ios::ate);
  if (!handle) {
    throw std::runtime_error("Could not open binary file: " + path);
  }
  const auto byte_size = static_cast<std::size_t>(handle.tellg());
  if (byte_size == expected_count * sizeof(double)) {
    return read_binary_vector<double>(path);
  }
  if (byte_size == expected_count * sizeof(float)) {
    const auto narrow = read_binary_vector<float>(path);
    return std::vector<double>(narrow.begin(), narrow.end());
  }
  throw std::runtime_error("Weights file size matches neither float32 nor float64: " + path);
}

void read_csr(
    const std::string& store_dir,
    const std::string& name,
    const std::string& indptr_file,
    const std::string& indices_file,
    const std::string& weights_file,
    std::vector<std::uint64_t>& indptr,
    std::vector<std::uint32_t>& indices,
    std::vector<double>& weights) {
  indptr = read_binary_vector<std::uint64_t>(join_path(store_dir, indptr_file));
  indices = read_binary_vector<std::uint32_t>(join_path(store_dir, indices_file));
  weights = read_weights(join_path(store_dir, weights_file), indices.size());
  if (!indptr.empty() && indptr.back() != indices.size()) {
    throw std::runtime_error("Layer indptr does not match nnz for layer: " + name);
  }
}

// Weighted degree of every gene in the layer's undirected view.
void compute_degree_sums(LayerCsr& layer) {
  const auto& indptr = layer.walk_indptr();
  const auto& weights = layer.walk_weights();
  const auto num_nodes = indptr.empty() ? 0U : indptr.size() - 1U;
  layer.degree_sums.assign(num_nodes, 0.0);
  for (std::size_t row = 0; row < num_nodes; ++row) {
    double total = 0.0;
    for (auto offset = indptr[row]; offset < indptr[row + 1]; ++offset) {
      total += weights[offset];
    }
    layer.degree_sums[row] = total;
  }
}

LayerCsr read_layer(
    const std::string& store_dir,
    const std::string& name,
    const std::string& indptr_file,
    const std::string& indices_file,
    const std::string& weights_file,
    std::uint32_t node_count,
    std::uint64_t edge_count,
    std::uint64_t stored_nnz,
    bool directed = false,
    std::size_t layer_index = 0) {
  LayerCsr layer;
  layer.name = name;
  layer.directed = directed;
  layer.node_count = node_count;
  layer.edge_count = edge_count;
  layer.stored_nnz = stored_nnz;
  read_csr(store_dir, name, indptr_file, indices_file, weights_file, layer.indptr, layer.indices, layer.weights);
  if (directed) {
    read_csr(store_dir, name,
             layer_file_name(layer_index, "in_indptr"), layer_file_name(layer_index, "in_indices"),
             layer_file_name(layer_index, "in_weights"),
             layer.in_indptr, layer.in_indices, layer.in_weights);
    read_csr(store_dir, name,
             layer_file_name(layer_index, "undirected_indptr"), layer_file_name(layer_index, "undirected_indices"),
             layer_file_name(layer_index, "undirected_weights"),
             layer.undirected_indptr, layer.undirected_indices, layer.undirected_weights);
    if (layer.in_indptr.size() != layer.indptr.size() || layer.undirected_indptr.size() != layer.indptr.size()) {
      throw std::runtime_error("Directed layer views have different gene counts for layer: " + name);
    }
  }
  compute_degree_sums(layer);
  return layer;
}

std::vector<std::string> load_binary_genes(const std::string& store_dir) {
  return read_binary_string_table(
      join_path(store_dir, "genes_data.bin"),
      join_path(store_dir, "genes_offsets.bin"));
}

std::vector<std::string> load_text_genes(const std::string& store_dir) {
  std::ifstream gene_file(join_path(store_dir, "genes.tsv"));
  if (!gene_file) {
    throw std::runtime_error("Could not open genes.tsv or binary gene metadata in store directory.");
  }

  std::vector<std::string> gene_ids;
  std::string line;
  while (std::getline(gene_file, line)) {
    if (line.empty()) {
      continue;
    }
    const auto parts = split_tab_line(line);
    if (parts.size() < 2) {
      throw std::runtime_error("Invalid line in genes.tsv: " + line);
    }
    const auto index = static_cast<std::uint32_t>(std::stoul(parts[0]));
    const auto& gene_id = parts[1];
    if (index != gene_ids.size()) {
      throw std::runtime_error("genes.tsv must use consecutive zero-based indices.");
    }
    gene_ids.push_back(gene_id);
  }
  return gene_ids;
}

std::vector<LayerCsr> load_binary_layers(const std::string& store_dir, const std::size_t gene_count) {
  const auto layer_names = read_binary_string_table(
      join_path(store_dir, "layer_names_data.bin"),
      join_path(store_dir, "layer_names_offsets.bin"));
  const auto node_counts = read_binary_vector<std::uint32_t>(join_path(store_dir, "layer_node_counts.bin"));
  // Store v3 names this file layer_edge_counts.bin; v2 stores (undirected only) used the older name.
  const auto edge_counts_path = file_exists(join_path(store_dir, "layer_edge_counts.bin"))
                                    ? join_path(store_dir, "layer_edge_counts.bin")
                                    : join_path(store_dir, "layer_undirected_edge_counts.bin");
  const auto edge_counts = read_binary_vector<std::uint64_t>(edge_counts_path);
  const auto stored_nnzs = read_binary_vector<std::uint64_t>(join_path(store_dir, "layer_stored_nnz.bin"));

  const auto layer_count = layer_names.size();
  std::vector<std::uint8_t> directed_flags(layer_count, 0U);
  if (file_exists(join_path(store_dir, "layer_directed.bin"))) {
    directed_flags = read_binary_vector<std::uint8_t>(join_path(store_dir, "layer_directed.bin"));
  }
  if (node_counts.size() != layer_count || edge_counts.size() != layer_count || stored_nnzs.size() != layer_count ||
      directed_flags.size() != layer_count) {
    throw std::runtime_error("Binary layer metadata length mismatch.");
  }

  std::vector<LayerCsr> layers;
  layers.reserve(layer_count);
  for (std::size_t layer_index = 0; layer_index < layer_count; ++layer_index) {
    auto layer = read_layer(
        store_dir,
        layer_names[layer_index],
        layer_file_name(layer_index, "indptr"),
        layer_file_name(layer_index, "indices"),
        layer_file_name(layer_index, "weights"),
        node_counts[layer_index],
        edge_counts[layer_index],
        stored_nnzs[layer_index],
        directed_flags[layer_index] != 0U,
        layer_index);
    if (!layer.indptr.empty() && layer.indptr.size() != gene_count + 1U) {
      throw std::runtime_error("Layer indptr length does not match gene count for layer: " + layer.name);
    }
    layers.push_back(std::move(layer));
  }
  return layers;
}

std::vector<LayerCsr> load_text_layers(const std::string& store_dir, const std::size_t gene_count) {
  std::ifstream layer_file(join_path(store_dir, "layers.tsv"));
  if (!layer_file) {
    throw std::runtime_error("Could not open layers.tsv or binary layer metadata in store directory.");
  }

  std::vector<LayerCsr> layers;
  std::string line;
  bool header_skipped = false;
  while (std::getline(layer_file, line)) {
    if (line.empty()) {
      continue;
    }
    if (!header_skipped) {
      header_skipped = true;
      continue;
    }

    const auto parts = split_tab_line(line);
    if (parts.size() < 8) {
      throw std::runtime_error("Invalid line in layers.tsv: " + line);
    }

    const auto layer_index = static_cast<std::size_t>(std::stoul(parts[0]));
    const auto& layer_name = parts[1];
    const auto& indptr_file = parts[2];
    const auto& indices_file = parts[3];
    const auto& weights_file = parts[4];
    const auto node_count = static_cast<std::uint32_t>(std::stoul(parts[5]));
    const auto edge_count = static_cast<std::uint64_t>(std::stoull(parts[6]));
    const auto stored_nnz = static_cast<std::uint64_t>(std::stoull(parts[7]));
    const bool directed = parts.size() >= 9U && parts[8] == "1";

    if (layer_index != layers.size()) {
      throw std::runtime_error("layers.tsv must use consecutive zero-based layer indices.");
    }

    auto layer = read_layer(
        store_dir,
        layer_name,
        indptr_file,
        indices_file,
        weights_file,
        node_count,
        edge_count,
        stored_nnz,
        directed,
        layer_index);
    if (!layer.indptr.empty() && layer.indptr.size() != gene_count + 1U) {
      throw std::runtime_error("Layer indptr length does not match gene count for layer: " + layer_name);
    }

    layers.push_back(std::move(layer));
  }
  return layers;
}

}  // namespace

GraphStore GraphStore::load(const std::string& store_dir) {
  GraphStore store;

  if (file_exists(join_path(store_dir, "genes_data.bin")) &&
      file_exists(join_path(store_dir, "genes_offsets.bin"))) {
    store.gene_ids_ = load_binary_genes(store_dir);
  } else {
    store.gene_ids_ = load_text_genes(store_dir);
  }
  for (std::size_t index = 0; index < store.gene_ids_.size(); ++index) {
    store.gene_to_index_[store.gene_ids_[index]] = static_cast<std::uint32_t>(index);
  }

  if (file_exists(join_path(store_dir, "layer_names_data.bin")) &&
      file_exists(join_path(store_dir, "layer_names_offsets.bin"))) {
    store.layers_ = load_binary_layers(store_dir, store.gene_ids_.size());
  } else {
    store.layers_ = load_text_layers(store_dir, store.gene_ids_.size());
  }
  for (std::size_t layer_index = 0; layer_index < store.layers_.size(); ++layer_index) {
    store.layer_name_to_index_[store.layers_[layer_index].name] = layer_index;
  }

  store.aggregate_layer_ = read_layer(
      store_dir,
      "aggregate",
      "aggregate_indptr.bin",
      "aggregate_indices.bin",
      "aggregate_weights.bin",
      store.num_genes(),
      0,
      0);
  if (!store.aggregate_layer_.indptr.empty() &&
      store.aggregate_layer_.indptr.size() != store.gene_ids_.size() + 1U) {
    throw std::runtime_error("Aggregate indptr length does not match gene count.");
  }

  return store;
}

bool GraphStore::has_gene(const std::string& gene_id) const {
  return gene_to_index_.find(gene_id) != gene_to_index_.end();
}

bool GraphStore::has_layer(const std::string& layer_name) const {
  return layer_name_to_index_.find(layer_name) != layer_name_to_index_.end();
}

std::uint32_t GraphStore::gene_index(const std::string& gene_id) const {
  const auto it = gene_to_index_.find(gene_id);
  if (it == gene_to_index_.end()) {
    throw std::runtime_error("Unknown gene ID: " + gene_id);
  }
  return it->second;
}

std::size_t GraphStore::layer_index(const std::string& layer_name) const {
  const auto it = layer_name_to_index_.find(layer_name);
  if (it == layer_name_to_index_.end()) {
    throw std::runtime_error("Unknown layer name: " + layer_name);
  }
  return it->second;
}

const std::string& GraphStore::gene_id(std::uint32_t index) const {
  return gene_ids_.at(index);
}

}  // namespace mentor
