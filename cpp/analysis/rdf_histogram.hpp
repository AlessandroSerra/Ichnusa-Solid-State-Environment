#pragma once

#include <span>
#include <vector>

std::vector<double> histogram_rdf(std::span<const double> positions,
                                  std::span<const double, 9> reduced_cell,
                                  std::span<const double, 9> reduced_cell_inv,
                                  bool is_orthorhombic, double r_max,
                                  std::size_t n_bins);
