#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace isse::analysis {

struct RdfHistogramResult {
  std::vector<double> bin_centers;
  std::vector<double> frame_rdf;
};

void normalize_rdf(std::span<double> counts, std::size_t n_atoms, double dr,
                   std::span<const double, 9> reduced_cell);

void histogram_rdf(std::span<const double> positions,
                   std::span<const double, 9> reduced_cell,
                   std::span<const double, 9> reduced_cell_inv,
                   bool is_orthorhombic, double r_max, std::size_t n_bins,
                   std::span<double> &counts);

RdfHistogramResult compute_rdf(std::span<const double> positions,
                               std::span<const double, 9> reduced_cell,
                               std::span<const double, 9> reduced_cell_inv,
                               bool is_orthorhombic, double r_max,
                               std::size_t n_bins, std::size_t n_frames,
                               std::size_t n_threads = 1);

RdfHistogramResult compute_partial_rdf(
    std::span<const double> positions, std::span<const double, 9> reduced_cell,
    std::span<const double, 9> reduced_cell_inv, bool is_orthorhombic,
    double r_max, std::size_t n_bins, std::size_t n_frames,
    std::span<const std::int64_t> species_ids,
    std::span<const std::int64_t> pair_matrix, std::size_t n_species,
    std::size_t n_pairs, std::size_t n_threads = 1);

} // namespace isse::analysis
