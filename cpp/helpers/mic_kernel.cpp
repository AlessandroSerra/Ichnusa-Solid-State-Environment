#include <array>
#include <cmath>
#include <span>

#include "mic_kernel.hpp"

namespace isse::geometry {

namespace {

template <typename Vector>
std::array<double, 3> multiply_row_vector(const Vector &vector,
                                          std::span<const double, 9> matrix) {
  std::array<double, 3> result{};
  for (std::size_t j = 0; j < 3; ++j) {
    for (std::size_t i = 0; i < 3; ++i) {
      result[j] += vector[i] * matrix[3 * i + j];
    }
  }
  return result;
}

}; // namespace

std::array<double, 3>
minimum_image_displacement(std::span<const double, 3> delta_cart,
                           std::span<const double, 9> reduced_cell,
                           std::span<const double, 9> reduced_cell_inv,
                           const bool is_orthorhombic) {
  auto delta_red = multiply_row_vector(delta_cart, reduced_cell_inv);

  if (is_orthorhombic) {
    for (auto &component : delta_red) {
      component -= std::rint(component);
    }
    return multiply_row_vector(delta_red, reduced_cell);
  }

  constexpr std::array<std::array<int, 3>, 27> offsets{{
      {-1, -1, -1}, {-1, -1, 0}, {-1, -1, 1}, {-1, 0, -1}, {-1, 0, 0},
      {-1, 0, 1},   {-1, 1, -1}, {-1, 1, 0},  {-1, 1, 1},  {0, -1, -1},
      {0, -1, 0},   {0, -1, 1},  {0, 0, -1},  {0, 0, 0},   {0, 0, 1},
      {0, 1, -1},   {0, 1, 0},   {0, 1, 1},   {1, -1, -1}, {1, -1, 0},
      {1, -1, 1},   {1, 0, -1},  {1, 0, 0},   {1, 0, 1},   {1, 1, -1},
      {1, 1, 0},    {1, 1, 1},
  }};

  for (auto &component : delta_red) {
    component = std::floor(component);
  }

  auto wrapped = multiply_row_vector(delta_red, reduced_cell);
  for (std::size_t i = 0; i < 3; ++i) {
    wrapped[i] = delta_cart[i] - wrapped[i];
  }

  auto best = wrapped;
  std::array<int, 3> best_offset{};

  for (const auto &offset : offsets) {
    std::array<int, 3> offset_difference{};
    for (std::size_t i = 0; i < 3; ++i) {
      offset_difference[i] = offset[i] - best_offset[i];
    }

    const auto correction =
        multiply_row_vector(offset_difference, reduced_cell);

    double delta_squared = 0.0;
    for (std::size_t i = 0; i < 3; ++i) {
      delta_squared += correction[i] * (2.0 * best[i] + correction[i]);
    }

    if (delta_squared < 0.0) {
      const auto translation = multiply_row_vector(offset, reduced_cell);
      for (std::size_t i = 0; i < 3; ++i) {
        best[i] = wrapped[i] + translation[i];
      }
      best_offset = offset;
    }
  }

  return best;
}

void pairwise_distances(std::span<const double> positions,
                        std::span<const double, 9> reduced_cell,
                        std::span<const double, 9> reduced_cell_inv,
                        bool is_orthorhombic, std::span<double> distances) {
  const std::size_t n = positions.size() / 3;
  for (std::size_t i = 0; i < n; ++i) {
    distances[i * n + i] = 0.0;
    for (std::size_t j = i + 1; j < n; ++j) {
      std::array<double, 3> delta{};
      for (std::size_t k = 0; k < 3; ++k) {
        delta[k] = positions[3 * i + k] - positions[3 * j + k];
      }
      const auto image = minimum_image_displacement(
          delta, reduced_cell, reduced_cell_inv, is_orthorhombic);
      const double distance = std::sqrt(
          image[0] * image[0] + image[1] * image[1] + image[2] * image[2]);
      distances[i * n + j] = distance;
      distances[j * n + i] = distance;
    }
  }
}

void pairwise_displacements(std::span<const double> positions,
                            std::span<const double, 9> reduced_cell,
                            std::span<const double, 9> reduced_cell_inv,
                            bool is_orthorhombic,
                            std::span<double> displacements) {

  const std::size_t n = positions.size() / 3;
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t k = 0; k < 3; ++k) {
      displacements[3 * (i * n + i) + k] = 0.0;
    }
    for (std::size_t j = i + 1; j < n; ++j) {
      std::array<double, 3> delta{};
      for (std::size_t k = 0; k < 3; ++k) {
        delta[k] = positions[3 * i + k] - positions[3 * j + k];
      }
      const auto image = minimum_image_displacement(
          delta, reduced_cell, reduced_cell_inv, is_orthorhombic);
      for (std::size_t k = 0; k < 3; ++k) {
        displacements[3 * (i * n + j) + k] = image[k];
        displacements[3 * (j * n + i) + k] = -image[k];
      }
    }
  }
}

void minimum_image_displacements(std::span<const double> displacements,
                                 std::span<const double, 9> reduced_cell,
                                 std::span<const double, 9> reduced_cell_inv,
                                 bool is_orthorhombic,
                                 std::span<double> mic_displacements) {

  const std::size_t n = displacements.size() / 3;
  for (std::size_t i = 0; i < n; ++i) {
    const std::array<double, 3> delta{displacements[3 * i],
                                      displacements[3 * i + 1],
                                      displacements[3 * i + 2]};
    const auto image = minimum_image_displacement(
        delta, reduced_cell, reduced_cell_inv, is_orthorhombic);
    for (std::size_t k = 0; k < 3; ++k) {
      mic_displacements[3 * i + k] = image[k];
    }
  }
}

} // namespace isse::geometry
