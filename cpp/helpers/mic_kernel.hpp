#pragma once

#include <array>
#include <span>

namespace isse::geometry {

std::array<double, 3>
minimum_image_displacement(std::span<const double, 3> delta_cart,
                           std::span<const double, 9> reduced_cell,
                           std::span<const double, 9> reduced_cell_inv,
                           const bool is_orthorhombic);

void pairwise_distances(std::span<const double> positions,
                        std::span<const double, 9> reduced_cell,
                        std::span<const double, 9> reduced_cell_inv,
                        bool is_orthorhombic, std::span<double> distances);

void pairwise_displacements(std::span<const double> positions,
                            std::span<const double, 9> reduced_cell,
                            std::span<const double, 9> reduced_cell_inv,
                            bool is_orthorhombic,
                            std::span<double> displacements);

void minimum_image_displacements(std::span<const double> displacements,
                                 std::span<const double, 9> reduced_cell,
                                 std::span<const double, 9> reduced_cell_inv,
                                 bool is_orthorhombic,
                                 std::span<double> mic_displacements);
} // namespace isse::geometry
